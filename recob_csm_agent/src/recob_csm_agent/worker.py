from __future__ import annotations

import contextlib
import io
import json
import sys
import traceback

from .evaluator import EvaluationError, run_trial_local


def main() -> int:
    payload = json.loads(sys.stdin.read())
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_trial_local(payload)
    except BaseException as exc:
        print(json.dumps({
            "error": f"{type(exc).__name__}: {exc}",
            "error_kind": "candidate" if isinstance(exc, EvaluationError) else "infrastructure",
            "traceback": traceback.format_exc(limit=8),
        }, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
