"""Read-only verification of packaged CEC sources and locally provisioned evidence."""
from __future__ import annotations
import ast
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from csm_evolve.paths import DATA_ROOT

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT.parent

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def verify_records():
    public = rows(DATA_ROOT / "public_results/cec2022_d10_public_baseline_runs.csv")
    seeds = [int(float(v)) for v in (DATA_ROOT / "cec2022_reference/input_data/Rand_Seeds.txt").read_text().split()]
    if len(seeds) != 1000:
        raise ValueError("Expected 1000 official seed values")
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    for item in protocol["selected_results"]:
        i = item["function_id"]
        code = ROOT / item["algorithm_path"]
        if hashlib.sha256(code.read_bytes()).hexdigest() != item["algorithm_sha256"]:
            raise ValueError(f"F{i}: selected source hash differs")
        code_text = code.read_text(encoding="utf-8-sig")
        ast.parse(code_text)
        text_hash = hashlib.sha256(code_text.encode("utf-8")).hexdigest()
        if text_hash != item["algorithm_text_sha256"]:
            raise ValueError(f"F{i}: selected source text hash differs")
        evidence = DATA_ROOT / "evidence" / f"F{i:02d}"
        record = json.loads((evidence / "generation_record.json").read_text(encoding="utf-8"))
        evaluation = json.loads((evidence / "evaluation.json").read_text(encoding="utf-8"))
        if (record["source_sha256"] != text_hash or evaluation["source_sha256"] != text_hash
                or record["name"] != evaluation["candidate_name"]
                or record["path"] != evaluation["path"] or record["path"] != item["selected_path"]
                or evaluation["generation"] != item["selected_generation"]
                or record["valid_runs"] != 10 or record["requested_runs"] != 10
                or evaluation["valid_runs"] != 10 or evaluation["requested_runs"] != 10
                or len(evaluation["run_results"]) != 10
                or record["search_score"] != evaluation["mean_error"]):
            raise ValueError(f"F{i}: selected candidate provenance differs")
        selection = DATA_ROOT / item["selection_evidence_path"]
        if selection.parent != evidence or selection.name not in {"selection.json", "generation_record.json"}:
            raise ValueError(f"F{i}: invalid selection evidence path")
        if selection.name == "selection.json":
            selection_record = json.loads(selection.read_text(encoding="utf-8"))
            if (selection_record["source_sha256"] != text_hash
                    or selection_record["generation"] != item["selected_generation"]
                    or selection_record["path"] != item["selected_path"]):
                raise ValueError(f"F{i}: selection record differs")
        elif record["status"] != "accepted" or record["committed"] is not True:
            raise ValueError(f"F{i}: selected candidate was not committed")
        raw = rows(evidence / f"f{i}_csm_results.csv")
        table = [r for r in rows(evidence / f"f{i}_csm_vs_public_baselines.csv")
                 if r.get("CEC问题", "").startswith(f"F{i} ")]
        if len(raw) != 30 or len(table) != 5:
            raise ValueError(f"F{i}: invalid final/comparison row count")
        if i == 1:
            if [int(r["运行编号"]) for r in raw] != list(range(1, 31)):
                raise ValueError("F1: invalid run identifiers")
            errors = [float(r["终点误差"]) for r in raw]
            feterms = [int(r["FEterm"]) for r in raw]
        else:
            expected = [seeds[((i - 1) * 30 + k) % 1000] for k in range(30)]
            if [int(r["seed"]) for r in raw] != expected:
                raise ValueError(f"F{i}: official seed mapping differs")
            errors = [float(r["cec_terminal_error"]) for r in raw]
            feterms = [int(r["nfe"]) for r in raw]
            for row in raw:
                if int(row["function_id"]) != i or row["status"] not in {"ok", "target_reached"}:
                    raise ValueError(f"F{i}: invalid function/status")
                if row["status"] == "ok" and int(row["nfe"]) != 200000:
                    raise ValueError(f"F{i}: incomplete FE budget")
        if not all(math.isfinite(e) and e >= 1e-8 for e in errors):
            raise ValueError(f"F{i}: invalid terminal error")
        if not all(1 <= fe <= 200000 for fe in feterms):
            raise ValueError(f"F{i}: invalid FEterm")
        groups = {}
        for row in public:
            if row.get("问题编号") == str(i):
                groups.setdefault(row["算法"], []).append((float(row["终点误差"]), int(row["FEterm"])))
        if len(groups) != 4 or any(len(v) != 30 for v in groups.values()):
            raise ValueError(f"F{i}: expected four baseline groups of 30 runs")
        csm = [row for row in table if row["算法"] not in groups]
        if len(csm) != 1:
            raise ValueError(f"F{i}: missing unique CSM comparison row")
        groups[csm[0]["算法"]] = list(zip(errors, feterms))
        ordered = sorted((error, fe, name) for name, pairs in groups.items() for error, fe in pairs)
        rank_sums = {name: 0.0 for name in groups}
        start = 0
        while start < len(ordered):
            end = start + 1
            while end < len(ordered) and ordered[end][:2] == ordered[start][:2]:
                end += 1
            rank = 151 - (start + 1 + end) / 2
            for _, _, name in ordered[start:end]:
                rank_sums[name] += rank
            start = end
        scores = {name: value - 465 for name, value in rank_sums.items()}
        for row in table:
            name = row["算法"]
            es = [v[0] for v in groups[name]]
            fs = [v[1] for v in groups[name]]
            expected = {
                "有效运行次数": 30,
                "终点误差最小值": min(es),
                "终点误差最大值": max(es),
                "终点误差中位数": statistics.median(es),
                "终点误差平均值": statistics.fmean(es),
                "终点误差样本标准差": statistics.stdev(es),
                "首次达标函数评估次数均值（FEterm）": statistics.fmean(fs),
                "首次达标函数评估次数样本标准差（FEterm）": statistics.stdev(fs),
                "本函数五算法比较秩总和": rank_sums[name],
                "本函数五算法比较得分": scores[name],
                "本函数五算法比较内位置": 1 + sum(v > scores[name] for v in scores.values()),
            }
            for key, value in expected.items():
                if not math.isclose(float(row[key]), value, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"F{i}: comparison mismatch: {name}, {key}")
        history = json.loads((DATA_ROOT / f"search/F{i:02d}/framework_history.json").read_text(encoding="utf-8"))
        manifest = json.loads((DATA_ROOT / f"search/F{i:02d}/run_manifest.json").read_text(encoding="utf-8"))
        if len(history) != item["completed_search_generations"] or manifest["last_completed_generation"] != len(history):
            raise ValueError(f"F{i}: search progress mismatch")

def main():
    manifest = json.loads((RELEASE / "data/MANIFEST.json").read_text(encoding="utf-8"))
    entries = [r for r in manifest["external_files"] if r.get("group") == "cec2022"]
    if not entries:
        raise ValueError("CEC2022 archive inventory is absent")
    for row in entries:
        path = DATA_ROOT / row["relative_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Provision external CEC2022 assets first: {path}; see cec2022/README.md")
        if path.stat().st_size != row["size_bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"External asset hash/size mismatch: {path}")
    provenance = json.loads((RELEASE / "provenance.json").read_text(encoding="utf-8"))
    code_rows = [r for r in provenance["files"] if r["path"].startswith("cec2022/")]
    for row in code_rows:
        if hashlib.sha256((RELEASE / row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Packaged code hash mismatch: {row['path']}")
    verify_records()
    print(f"PASS: {len(code_rows)} CEC source hashes; {len(entries)} external asset hashes; 12 x 30 final records; F2-F12 official seeds; all comparison statistics and five-method ranks.")

if __name__ == "__main__":
    main()
