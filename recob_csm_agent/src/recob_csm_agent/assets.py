from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT.parent / "outputs" / "recob_csm_agent"
CACHE_ROOT = Path(os.environ.get(
    "RECOB_DATA_ROOT", ROOT.parent / "data" / "raw" / "recob_csm_agent" / "upstream"
)).resolve()
CONFIG = json.loads((ROOT / "config" / "experiment.json").read_text(encoding="utf-8"))
REPOSITORY = CONFIG["benchmark"]["repository"]
REVISION = CONFIG["benchmark"]["revision"]
BASE = f"https://api.github.com/repos/{REPOSITORY}"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}"
MEDIA = f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}"
_TREE: dict[str, dict[str, Any]] | None = None
_VERIFIED: set[tuple[str, str]] = set()
_DOWNLOAD_LOCKS: dict[str, threading.Lock] = {}
_DOWNLOAD_LOCKS_GUARD = threading.Lock()
_TREE_CACHE = CACHE_ROOT / "metadata" / f"tree_{REVISION}.json"
_LFS_CACHE = CACHE_ROOT / "metadata" / f"lfs_{REVISION}.json"
_LFS_EXPECTATIONS: dict[str, dict[str, Any]] | None = None
_METADATA_LOCK = threading.RLock()


class AssetError(RuntimeError):
    pass


def _headers() -> dict[str, str]:
    return {"User-Agent": "RECOB-CSM-Agent", "Accept": "application/vnd.github+json"}


def _curl_executable() -> str:
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if not executable:
        raise AssetError("Windows curl.exe is required because Python HTTPS requests are unavailable here.")
    return executable


def _run_curl(command: list[str], url: str) -> subprocess.CompletedProcess[bytes]:
    for attempt in range(3):
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode == 0:
            return result
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        transient_http = re.search(r"(?:HTTP|error:)\s*(?:429|5\d\d)", detail, re.IGNORECASE)
        transient_curl = result.returncode in {5, 6, 7, 18, 28, 35, 52, 55, 56}
        if attempt < 2 and (transient_curl or transient_http):
            time.sleep(attempt + 1)
            continue
        raise AssetError(
            f"Asset request failed for {url} (curl exit {result.returncode}): {detail}"
        )
    raise AssetError(f"Asset request failed for {url} after retries.")


def _curl_bytes(url: str, headers: dict[str, str], timeout: int) -> bytes:
    command = [
        _curl_executable(), "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "30", "--max-time", str(timeout),
    ]
    for name, value in headers.items():
        command.extend(["--header", f"{name}: {value}"])
    command.append(url)
    return _run_curl(command, url).stdout


def _curl_download(url: str, headers: dict[str, str], timeout: int, target: Path) -> None:
    command = [
        _curl_executable(), "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "30", "--max-time", str(timeout), "--output", str(target),
    ]
    for name, value in headers.items():
        command.extend(["--header", f"{name}: {value}"])
    command.append(url)
    _run_curl(command, url)


def _powershell_bytes(url: str, headers: dict[str, str], timeout: int) -> bytes:
    executable = shutil.which("powershell.exe") or shutil.which("powershell")
    if not executable:
        raise AssetError("PowerShell is unavailable for the pinned GitHub blob fallback.")

    def quote(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    header_lines = "; ".join(f"$headers[{quote(name)}]={quote(value)}" for name, value in headers.items())
    script = (
        "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; $headers=@{}; "
        + header_lines
        + "; $response=Invoke-WebRequest -UseBasicParsing -Uri " + quote(url)
        + f" -Headers $headers -TimeoutSec {int(timeout)}; [Console]::Out.Write($response.Content)"
    )
    result = subprocess.run(
        [executable, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise AssetError(f"Pinned GitHub blob fallback failed: {detail}")
    return result.stdout


def _lfs_expectations() -> dict[str, dict[str, Any]]:
    global _LFS_EXPECTATIONS
    with _METADATA_LOCK:
        if _LFS_EXPECTATIONS is not None:
            return _LFS_EXPECTATIONS
        if not _LFS_CACHE.is_file():
            _LFS_EXPECTATIONS = {}
            return _LFS_EXPECTATIONS
        cached = json.loads(_LFS_CACHE.read_text(encoding="utf-8"))
        if cached.get("revision") != REVISION or not isinstance(cached.get("assets"), dict):
            raise AssetError(f"Cached RECOB LFS index is invalid: {_LFS_CACHE}")
        _LFS_EXPECTATIONS = cached["assets"]
        return _LFS_EXPECTATIONS


def _save_lfs_expectation(relative: str, sha256: str, size: int) -> None:
    global _LFS_EXPECTATIONS
    with _METADATA_LOCK:
        expectations = dict(_lfs_expectations())
        expectations[relative] = {"sha256": sha256, "size": size}
        _LFS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        temporary = _LFS_CACHE.with_suffix(".json.part")
        temporary.write_text(
            json.dumps({"revision": REVISION, "assets": expectations}), encoding="utf-8"
        )
        temporary.replace(_LFS_CACHE)
        _LFS_EXPECTATIONS = expectations


def _repo_tree() -> dict[str, dict[str, Any]]:
    global _TREE
    if _TREE is not None:
        return _TREE
    if _TREE_CACHE.is_file():
        cached = json.loads(_TREE_CACHE.read_text(encoding="utf-8"))
        if cached.get("revision") != REVISION or not isinstance(cached.get("tree"), dict):
            raise AssetError(f"Cached RECOB file index is invalid: {_TREE_CACHE}")
        _TREE = cached["tree"]
        return _TREE

    commit = json.loads(_curl_bytes(f"{BASE}/git/commits/{REVISION}", _headers(), 30))
    if commit.get("sha") != REVISION:
        raise AssetError("GitHub returned a different RECOB revision.")
    tree_sha = commit["tree"]["sha"]
    payload = json.loads(_curl_bytes(
        f"{BASE}/git/trees/{tree_sha}?recursive=1", _headers(), 60
    ))
    if payload.get("truncated"):
        raise AssetError("RECOB file index was truncated; refusing an incomplete asset set.")
    _TREE = {item["path"]: item for item in payload["tree"] if item.get("type") == "blob"}
    _TREE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    temporary = _TREE_CACHE.with_suffix(".json.part")
    temporary.write_text(json.dumps({"revision": REVISION, "tree": _TREE}), encoding="utf-8")
    temporary.replace(_TREE_CACHE)
    return _TREE


def _git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def _github_blob(relative: str, sha: str) -> bytes:
    url = f"{BASE}/git/blobs/{sha}"
    try:
        payload_bytes = _curl_bytes(url, _headers(), 60)
    except AssetError:
        payload_bytes = _powershell_bytes(url, _headers(), 60)
    payload = json.loads(payload_bytes)
    if payload.get("sha") != sha or payload.get("encoding") != "base64":
        raise AssetError(f"GitHub returned an invalid pinned blob for {relative}.")
    data = base64.b64decode(payload["content"])
    if _git_blob_sha(data) != sha:
        raise AssetError(f"Git blob hash mismatch for {relative}.")
    return data


def _safe_target(relative: str) -> Path:
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        raise AssetError(f"Unsafe RECOB asset path: {relative}")
    target = (CACHE_ROOT / Path(*path.parts)).resolve()
    try:
        target.relative_to(CACHE_ROOT.resolve())
    except ValueError as exc:
        raise AssetError(f"Asset path escapes the task cache: {relative}") from exc
    return target


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _download_unlocked(relative: str, entry: dict[str, Any]) -> Path:
    target = _safe_target(relative)
    cache_key = (relative, entry["sha"])
    if cache_key in _VERIFIED and target.is_file():
        return target
    if target.is_file() and _git_blob_sha(target.read_bytes()) == entry["sha"]:
        _VERIFIED.add(cache_key)
        return target
    expectations = _lfs_expectations()
    expected = expectations.get(relative)
    if expected:
        expected_sha = str(expected["sha256"])
        expected_size = int(expected["size"])
        if target.is_file():
            actual_sha, actual_size = _sha256_file(target)
            if actual_sha == expected_sha and actual_size == expected_size:
                _VERIFIED.add(cache_key)
                return target
            raise AssetError(f"Cached RECOB asset failed its LFS hash check: {target}")
    else:
        try:
            pointer = _curl_bytes(f"{RAW}/{relative}", _headers(), 20)
        except AssetError:
            try:
                pointer = _powershell_bytes(f"{RAW}/{relative}", _headers(), 60)
            except AssetError:
                pointer = None
        if pointer is None or _git_blob_sha(pointer) != entry["sha"]:
            pointer = _github_blob(relative, entry["sha"])
        if _git_blob_sha(pointer) != entry["sha"]:
            raise AssetError(f"Git blob hash mismatch for {relative}.")

        match = re.search(rb"oid sha256:([0-9a-f]{64})\nsize (\d+)\n", pointer)
        if pointer.startswith(b"version https://git-lfs.github.com/spec/v1") and match:
            expected_sha = match.group(1).decode("ascii")
            expected_size = int(match.group(2))
            _save_lfs_expectation(relative, expected_sha, expected_size)
        else:
            expected_sha = ""
            expected_size = 0
            if target.is_file():
                raise AssetError(f"Cached RECOB asset failed its Git hash check: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".part")
            try:
                temp.write_bytes(pointer)
                os.replace(temp, target)
                _VERIFIED.add(cache_key)
            finally:
                if temp.exists():
                    temp.unlink()
            return target

    if target.is_file():
        actual_sha, actual_size = _sha256_file(target)
        if actual_sha == expected_sha and actual_size == expected_size:
            _VERIFIED.add(cache_key)
            return target
        raise AssetError(f"Cached RECOB asset failed its LFS hash check: {target}")

    download_url = f"{MEDIA}/{relative}"
    download_timeout = 180
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".part")
    try:
        _curl_download(download_url, _headers(), download_timeout, temp)
        actual_sha, actual_size = _sha256_file(temp)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise AssetError(f"Git LFS hash or size mismatch for {relative}.")
        os.replace(temp, target)
        _VERIFIED.add(cache_key)
    finally:
        if temp.exists():
            temp.unlink()
    return target


def _download(relative: str, entry: dict[str, Any]) -> Path:
    with _DOWNLOAD_LOCKS_GUARD:
        lock = _DOWNLOAD_LOCKS.setdefault(relative, threading.Lock())
    with lock:
        return _download_unlocked(relative, entry)


def ensure_registry_assets() -> Path:
    tree = _repo_tree()
    required = (
        "src/chembench_surrogates/configs/tasks.json",
    )
    for path in required:
        if path not in tree:
            raise AssetError(f"RECOB registry asset is missing at revision {REVISION}: {path}")
        _download(path, tree[path])
    return CACHE_ROOT


def list_task_ids() -> list[str]:
    ensure_registry_assets()
    path = CACHE_ROOT / "src" / "chembench_surrogates" / "configs" / "tasks.json"
    tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    enabled = {item["task_id"] for item in tasks if item.get("optimization_enabled")}
    return [task_id for task_id in CONFIG["suite_tasks"]["single_objective"] if task_id in enabled]


def ensure_task_assets(task_id: str, *, include_baselines: bool = False) -> Path:
    ensure_registry_assets()
    tree = _repo_tree()
    if task_id not in list_task_ids():
        raise AssetError(f"Unknown RECOB optimization task: {task_id}")
    children = [task_id]
    selected: set[str] = {
        path for path in tree
        if path.startswith("src/chembench_surrogates/")
        or path in {
            "src/chembench/configs/trajectory_scoring.json",
            "src/chembench/configs/trajectory_scoring.sha256",
        }
    }
    selected.update(
        path for path in tree
        if path.startswith(f"experiments/common/initial_designs/{task_id}/")
        or path == "experiments/common/initial_designs/initial_design_manifest.json"
    )
    for child in children:
        prefix = f"models/deployment/{child}/"
        selected.update(path for path in tree if path.startswith(prefix))

    if include_baselines:
        marker = f"__{task_id}__trial_"
        prefix = "results/main/single_objective/raw/"
        selected.update(
            path for path in tree
            if path.startswith(prefix) and marker in path
            and path.endswith(("/evaluation_history.csv", "/run_summary.json"))
        )

    for path in sorted(selected):
        _download(path, tree[path])

    expected = CACHE_ROOT / "experiments" / "common" / "initial_designs" / task_id
    if not expected.is_dir() or len(list(expected.glob("trial_*.csv"))) != 20:
        raise AssetError(f"Official 20-trial shared starts are unavailable for {task_id}.")
    return CACHE_ROOT
