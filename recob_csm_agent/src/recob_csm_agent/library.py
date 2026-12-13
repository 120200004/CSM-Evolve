from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any


class CSMLibrary:
    """Deterministic P/R/E state; E holds descriptions of replaced active members."""

    def __init__(self, run_dir: str | Path, capacity: int = 10):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "library.json"
        self.capacity = int(capacity)
        self.P: dict[str, dict[str, Any]] = {}
        self.R: dict[str, dict[str, Any]] = {}
        self.E: list[dict[str, Any]] = []

    def names(self) -> list[str]:
        return list(self.P)

    def best_name(self) -> str:
        return min(self.P, key=lambda name: float(self.P[name]["score"]), default="")

    def worst_name(self) -> str:
        return max(self.P, key=lambda name: float(self.P[name]["score"]), default="")

    def record(self, name: str, *, include_source: bool = False) -> dict[str, Any]:
        item = {
            "name": name,
            "source_sha256": hashlib.sha256(self.P[name]["source"].encode("utf-8")).hexdigest(),
            "profile": self.R[name]["profile"],
            "performance": self.R[name]["performance"],
        }
        if include_source:
            item["source"] = self.P[name]["source"]
        return item

    def records(self) -> list[dict[str, Any]]:
        return [self.record(name) for name in self.names()]

    def add_initial(self, name: str, source: str, profile: dict[str, Any], performance: dict[str, Any]) -> None:
        if name in self.P or len(self.P) >= self.capacity:
            raise ValueError(f"Invalid or duplicate initial optimizer: {name}")
        self.P[name] = {"source": source, "score": float(performance["score"])}
        self.R[name] = {"profile": profile, "performance": performance}
        self.save()

    def accept(
        self,
        *,
        path: str,
        name: str,
        source: str,
        profile: dict[str, Any],
        performance: dict[str, Any],
        generation: int,
    ) -> tuple[bool, str, str]:
        accepted, reason, replaced = self.preview_acceptance(
            path=path, name=name, performance=performance
        )
        if not accepted:
            return False, reason, ""

        if replaced:
            retired = self.R.pop(replaced)
            self.E.append({
                "name": replaced,
                "source_sha256": hashlib.sha256(self.P[replaced]["source"].encode("utf-8")).hexdigest(),
                "profile": retired["profile"],
                "performance": retired["performance"],
                "replaced_by": name,
                "decision_reason": reason,
                "path": path,
                "generation": int(generation),
            })
            self.P.pop(replaced)
        self.P[name] = {"source": source, "score": float(performance["score"])}
        self.R[name] = {"profile": profile, "performance": performance}
        self.save()
        return True, reason, replaced

    def preview_acceptance(
        self,
        *,
        path: str,
        name: str,
        performance: dict[str, Any],
    ) -> tuple[bool, str, str]:
        if name in self.P:
            return False, "duplicate optimizer name", ""
        score = float(performance["score"])
        if not math.isfinite(score):
            return False, "candidate has no finite screening score", ""
        best_name, worst_name = self.best_name(), self.worst_name()
        worst_score = float(self.P[worst_name]["score"]) if worst_name else math.inf
        best_score = float(self.P[best_name]["score"]) if best_name else math.inf
        replaced = ""
        if path == "crossover":
            if score >= worst_score:
                return False, "crossover must improve on the current worst score", ""
            replaced = worst_name if len(self.P) >= self.capacity else ""
        elif path == "mutation":
            if len(self.P) < self.capacity:
                replaced = ""
            elif score < worst_score:
                replaced = worst_name
            else:
                return False, "full library and mutation did not improve on the worst score", ""
        elif path == "greedy":
            if score >= best_score:
                return False, "greedy candidate must improve on the current best score", ""
            replaced = best_name
        else:
            raise ValueError(f"Unknown CSM path: {path}")
        return True, "accepted under path rule", replaced

    def save(self) -> None:
        payload = {
            "capacity": self.capacity,
            "P": self.P,
            "R": self.R,
            "E": self.E,
        }
        temporary = self.path.with_suffix(".json.part")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        os.replace(temporary, self.path)

    def load(self) -> None:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.restore(payload)

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "P": self.P,
            "R": self.R,
            "E": self.E,
        }

    def restore(self, payload: dict[str, Any]) -> None:
        self.capacity = int(payload["capacity"])
        self.P = payload["P"]
        self.R = payload["R"]
        self.E = payload["E"]
        if set(self.P) != set(self.R) or len(self.P) > self.capacity:
            raise ValueError("Saved P/R/E library state is inconsistent.")


def safe_name(value: str, fallback: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_-")[:48]
    return name or fallback
