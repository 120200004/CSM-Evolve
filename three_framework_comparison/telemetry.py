"""Persist one complete, credential-free record per LLM request attempt."""

import json
import os
import re
import time
import uuid
from pathlib import Path


def assert_generic_prompt(messages):
    content = "\n".join(str(message.get("content", "")) for message in messages)
    data_root = Path(os.environ.get(
        "TSPLIB_DATA_ROOT", Path(__file__).resolve().parents[1] / "data/raw/tsplib"
    ))
    instances = tuple(data_root.glob("*.tsp"))
    if not instances:
        raise FileNotFoundError(f"No TSPLIB instances found in {data_root}")
    for path in instances:
        pattern = rf"(?<![A-Za-z0-9]){re.escape(path.stem)}(?![A-Za-z0-9])"
        if re.search(pattern, content, flags=re.IGNORECASE):
            raise ValueError("An instance identifier appeared in an LLM prompt")


def record_llm(framework, request, response=None, error=None, started=None):
    root = os.environ.get("COMPARISON_LOG_DIR")
    if not root:
        raise RuntimeError("COMPARISON_LOG_DIR must be set for LLM telemetry")
    directory = Path(root) / "llm_requests" / framework
    directory.mkdir(parents=True, exist_ok=True)
    model_name = os.environ.get("COMPARISON_MODEL", "")

    def scrub(value):
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()
                    if key.lower() not in {"model", "model_name", "model_id"}}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            if model_name:
                value = value.replace(model_name, "[REDACTED]")
            secret = os.environ.get("TAIGW_API_KEY", "")
            return value.replace(secret, "[REDACTED_API_KEY]") if secret else value
        return value

    payload = {
        "framework": framework,
        "timestamp_unix": time.time(),
        "elapsed_seconds": time.time() - started if started is not None else None,
        "request": scrub(request),
        "response": scrub(response.model_dump(mode="json")) if response is not None else None,
        "error": scrub(str(error)) if error is not None else None,
    }
    if os.environ.get("TAIGW_API_KEY"):
        encoded = json.dumps(payload, ensure_ascii=False)
        encoded = encoded.replace(os.environ["TAIGW_API_KEY"], "[REDACTED_API_KEY]")
        payload = json.loads(encoded)
    path = directory / f"{time.time_ns()}_{uuid.uuid4().hex}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
