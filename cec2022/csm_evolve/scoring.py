from __future__ import annotations

import numpy as np


def normalized_selection_probabilities(scores: dict[str, dict]) -> dict[str, float]:
    valid = {
        name: float(record.get("search_score", record.get("mean_error")))
        for name, record in scores.items()
        if isinstance(record, dict)
        and isinstance(record.get("search_score", record.get("mean_error")), (int, float))
        and np.isfinite(record.get("search_score", record.get("mean_error")))
    }
    if not valid:
        return {}
    values = np.asarray(list(valid.values()), dtype=float)
    if np.max(values) == np.min(values):
        probability = 1.0 / len(valid)
        return {name: probability for name in valid}
    weights = {name: (np.max(values) - value) / (np.max(values) - np.min(values)) + 0.1 for name, value in valid.items()}
    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}
