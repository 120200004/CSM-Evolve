"""Isolated worker for one candidate and one fixed seed."""

import json
import random
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    candidate_path = Path(sys.argv[1])
    seed = int(sys.argv[2])
    random.seed(seed)
    np.random.seed(seed)
    distances = np.load("distances.npy")
    namespace = {"__name__": "evaluated_candidate", "__file__": str(candidate_path)}
    exec(compile(candidate_path.read_text(encoding="utf-8"), str(candidate_path), "exec"), namespace)
    framework = sys.argv[3]
    result = (namespace["solve_tsp"](distances.copy()) if framework == "csm"
              else namespace["solve_tsp"](distances.copy(), 1000))
    tour = result[0] if isinstance(result, tuple) else result
    print(json.dumps({"tour": np.asarray(tour).tolist()}))


if __name__ == "__main__":
    main()
