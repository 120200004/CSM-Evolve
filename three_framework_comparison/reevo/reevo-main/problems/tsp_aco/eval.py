"""Adapted ReEvo TSP evaluation on one fixed TSPLIB instance."""

import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from protocol import FINAL_SEEDS, INSTANCES, SEEDS, score_candidate, summarize_records


def main():
    print("[*] Running adapted ReEvo TSP evaluation", flush=True)
    candidate = Path(os.environ.get("REEVO_CANDIDATE_PATH", Path(__file__).with_name("gpt.py")))
    final = len(sys.argv) > 3 and sys.argv[3] == "val"
    instances = ((os.environ["COMPARISON_INSTANCE"],) if os.environ.get("COMPARISON_SMOKE") == "1"
                 else INSTANCES) if final else (os.environ["COMPARISON_INSTANCE"],)
    output_dir = Path(os.environ["COMPARISON_LOG_DIR"]) / "candidate_evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    for instance in instances:
        records = score_candidate(candidate, instance, framework="reevo", final=final)
        output = (output_dir.parent / f"final_{instance}_evaluation.json" if final
                  else output_dir / f"{time.time_ns()}_{uuid.uuid4().hex}.json")
        output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        if any(record["status"] != "ok" for record in records):
            raise RuntimeError(f"Candidate failed at least one seed; details: {output}")
        summary = summarize_records(records, len(FINAL_SEEDS) if final else len(SEEDS))
        if final:
            (output_dir.parent / f"final_{instance}_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{instance}: {summary}", flush=True)
        else:
            print(f"mean_score={summary['mean']}", flush=True)
            print(summary["best"], flush=True)


if __name__ == "__main__":
    main()
