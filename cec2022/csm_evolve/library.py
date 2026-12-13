from __future__ import annotations

import ast
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCORE_TIE_TOLERANCE = 1e-12


class CSMLibrary:
    """Three-library CSM state: active code, active descriptions, retired descriptions."""

    def __init__(self, root: str | Path, capacity: int = 30):
        self.root = Path(root)
        self.active_dir = self.root / "algorithms"
        self.profiles_path = self.root / "algorithm_profiles.json"
        self.scores_path = self.root / "performance_records.json"
        self.names_path = self.root / "algorithm_names.json"
        self.eliminated_path = self.root / "eliminated_profiles.json"
        self.capacity = int(capacity)
        self.active_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_json(self.profiles_path, {})
        self._ensure_json(self.scores_path, {})
        self._ensure_json(self.names_path, [])
        self._ensure_json(self.eliminated_path, {})

    @staticmethod
    def _ensure_json(path: Path, default: Any) -> None:
        if not path.exists():
            path.write_text(json.dumps(default, indent=2), encoding="utf-8")

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)

    @staticmethod
    def _filename(name: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
        if not safe:
            raise ValueError("algorithm name has no safe filename characters")
        return safe[:64] + ".py"

    @staticmethod
    def _code_signature(code: str) -> str | None:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    node.body.pop(0)
        return ast.dump(tree, include_attributes=False)

    def duplicate_name(self, code: str) -> str:
        signature = self._code_signature(code)
        if signature is None:
            return ""
        for name in self.names():
            try:
                existing_signature = self._code_signature(self.code(name))
            except OSError:
                continue
            if existing_signature is not None and existing_signature == signature:
                return name
        return ""

    def names(self) -> list[str]:
        return list(self._read_json(self.names_path, []))

    def profiles(self) -> dict[str, dict[str, Any]]:
        return self._read_json(self.profiles_path, {})

    def scores(self) -> dict[str, dict[str, Any]]:
        return self._read_json(self.scores_path, {})

    def eliminated_profiles(self) -> dict[str, dict[str, Any]]:
        return self._read_json(self.eliminated_path, {})

    def code(self, name: str) -> str:
        return (self.active_dir / self._filename(name)).read_text(encoding="utf-8")

    def records(self) -> list[dict[str, Any]]:
        profiles, scores = self.profiles(), self.scores()
        return [
            {"name": name, "profile": profiles.get(name, {}), "performance": scores.get(name, {})}
            for name in self.names()
        ]

    def best_name(self) -> str:
        scores = self.scores()
        return min(self.names(), key=lambda name: self._score_key(scores.get(name, {})), default="")

    def worst_name(self) -> str:
        scores = self.scores()
        return max(self.names(), key=lambda name: self._score_key(scores.get(name, {})), default="")

    def _worst_non_best_name(self, best_name: str) -> str:
        scores = self.scores()
        candidates = [name for name in self.names() if name != best_name]
        return max(candidates, key=lambda name: self._score_key(scores.get(name, {})), default="")

    @staticmethod
    def _score(record: dict[str, Any]) -> float:
        value = record.get("search_score", record.get("mean_error"))
        return float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else math.inf

    @classmethod
    def _score_key(cls, record: dict[str, Any]) -> tuple[float, float]:
        error = cls._score(record)
        value = record.get("mean_fe_term")
        fe_term = float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else math.inf
        return error, fe_term

    @staticmethod
    def _compare_keys(left: tuple[float, float], right: tuple[float, float]) -> int:
        if abs(left[0] - right[0]) > SCORE_TIE_TOLERANCE:
            return -1 if left[0] < right[0] else 1
        if left[1] == right[1]:
            return 0
        return -1 if left[1] < right[1] else 1

    @staticmethod
    def _evaluation_protocol(evaluation: dict[str, Any]) -> tuple[int, int] | None:
        try:
            requested_runs = int(evaluation["requested_runs"])
            valid_runs = int(evaluation["valid_runs"])
            fe_budget = int(evaluation["fe_budget"])
            score = float(evaluation.get("mean_error"))
        except (KeyError, TypeError, ValueError):
            return None
        if (
            requested_runs < 1
            or valid_runs != requested_runs
            or fe_budget < 1
            or not math.isfinite(score)
        ):
            return None
        return requested_runs, fe_budget

    def _matches_active_protocol(self, evaluation: dict[str, Any]) -> bool:
        protocol = self._evaluation_protocol(evaluation)
        if protocol is None:
            return False
        records = self.scores()
        if not records:
            return True
        first = next(iter(records.values()))
        return protocol == (int(first.get("requested_runs", -1)), int(first.get("fe_budget", -1)))

    def initialize_entry(self, name: str, code: str, profile: dict[str, Any], evaluation: dict[str, Any]) -> None:
        if name in self.names() or not code.strip():
            raise ValueError(f"invalid or duplicate initial algorithm: {name}")
        if not self._matches_active_protocol(evaluation):
            raise ValueError("initial algorithm evaluation must have complete runs under the shared search protocol")
        (self.active_dir / self._filename(name)).write_text(code, encoding="utf-8")
        profiles, scores = self.profiles(), self.scores()
        profiles[name] = profile
        scores[name] = self._performance_record(evaluation)
        self._write_json(self.names_path, self.names() + [name])
        self._write_json(self.profiles_path, profiles)
        self._write_json(self.scores_path, scores)

    def acceptance(
        self,
        path: str,
        candidate_score: float,
        candidate_fe_term: float | None = None,
    ) -> tuple[bool, str, str]:
        names = self.names()
        if not math.isfinite(candidate_score):
            return False, "candidate has no finite search score", ""
        best_name, worst_name = self.best_name(), self.worst_name()
        candidate_key = (
            float(candidate_score),
            float(candidate_fe_term) if candidate_fe_term is not None and math.isfinite(float(candidate_fe_term)) else math.inf,
        )
        worst_key = self._score_key(self.scores().get(worst_name, {})) if worst_name else (math.inf, math.inf)
        best_key = self._score_key(self.scores().get(best_name, {})) if best_name else (math.inf, math.inf)

        if path == "crossover":
            comparison = self._compare_keys(candidate_key, worst_key)
            if names and comparison > 0:
                return False, "crossover must outperform the current worst", ""
            replaced = worst_name if len(names) >= self.capacity else ""
            if names and comparison == 0:
                if replaced == best_name:
                    replaced = self._worst_non_best_name(best_name)
                    if not replaced:
                        return False, "ties current best and no non-best entry can be replaced", ""
                return True, f"ties current worst within {SCORE_TIE_TOLERANCE:g}", replaced
            return True, "outperforms current worst", replaced
        if path == "mutation":
            if len(names) < self.capacity:
                return True, "library has free capacity", ""
            comparison = self._compare_keys(candidate_key, worst_key)
            if comparison <= 0:
                if comparison == 0:
                    replaced = worst_name
                    if replaced == best_name:
                        replaced = self._worst_non_best_name(best_name)
                        if not replaced:
                            return False, "ties current best and no non-best entry can be replaced", ""
                    return True, f"ties current worst within {SCORE_TIE_TOLERANCE:g}", replaced
                return True, "outperforms current worst", worst_name
            return False, "full library and mutation does not outperform current worst", ""
        if path == "greedy":
            if not best_name:
                return True, "outperforms current best", best_name
            comparison = self._compare_keys(candidate_key, best_key)
            if comparison < 0:
                return True, "outperforms current best", best_name
            if comparison == 0:
                tie_reason = f"ties current best within {SCORE_TIE_TOLERANCE:g}"
                if len(names) < self.capacity:
                    return True, f"{tie_reason}; retained alongside current best", ""
                worst_non_best = self._worst_non_best_name(best_name)
                if not worst_non_best:
                    return False, f"{tie_reason}; full library has no non-best entry to replace", ""
                return True, f"{tie_reason}; full library replaces current worst non-best", worst_non_best
            return False, "greedy must outperform the current best", ""
        raise ValueError(f"unknown CSM path: {path}")

    def commit_candidate(
        self,
        *,
        path: str,
        name: str,
        code: str,
        profile: dict[str, Any],
        evaluation: dict[str, Any],
        expected_replaced: str,
    ) -> tuple[bool, str]:
        if not self._matches_active_protocol(evaluation):
            return False, "candidate evaluation is incomplete or uses a different search protocol"
        if name in self.names():
            return False, "candidate name already exists"
        duplicate = self.duplicate_name(code)
        if duplicate:
            return False, f"candidate code duplicates active algorithm {duplicate}"
        candidate_best = self._score(evaluation)
        accepted, reason, replaced = self.acceptance(
            path, candidate_best, evaluation.get("mean_fe_term")
        )
        if not accepted or replaced != expected_replaced:
            return False, reason if not accepted else "library changed before update"

        names = self.names()
        profiles, scores = self.profiles(), self.scores()
        eliminated = self.eliminated_profiles()
        if replaced:
            old_score = self._score(scores.get(replaced, {}))
            old_profile = dict(profiles.get(replaced, {}))
            old_profile.update({
                "original_name": replaced,
                "replaced_by": name,
                "old_performance": old_score,
                "old_performance_record": dict(scores.get(replaced, {})),
                "elimination_reason": f"{path} replacement: {reason}",
                "elimination_timestamp": datetime.now(timezone.utc).isoformat(),
            })
            eliminated[replaced] = old_profile
            names.remove(replaced)
            profiles.pop(replaced, None)
            scores.pop(replaced, None)

        names.append(name)
        profiles[name] = profile
        scores[name] = self._performance_record(evaluation)
        (self.active_dir / self._filename(name)).write_text(code, encoding="utf-8")
        self._write_json(self.names_path, names)
        self._write_json(self.profiles_path, profiles)
        self._write_json(self.scores_path, scores)
        self._write_json(self.eliminated_path, eliminated)
        if replaced:
            old_code = self.active_dir / self._filename(replaced)
            if old_code.exists():
                old_code.unlink()
        return True, reason

    @staticmethod
    def _performance_record(evaluation: dict[str, Any]) -> dict[str, Any]:
        mean_fe_term = evaluation.get("mean_fe_term")
        std_fe_term = evaluation.get("std_fe_term")
        median_fe_term = evaluation.get("median_fe_term")
        return {
            **{key: evaluation[key] for key in ("best_error", "worst_error", "std_error", "median_error")
               if isinstance(evaluation.get(key), (int, float)) and math.isfinite(float(evaluation[key]))},
            "search_score": float(evaluation["mean_error"]),
            "best": float(evaluation["best"]),
            "worst": float(evaluation.get("worst", evaluation["best"])),
            "mean": float(evaluation["mean"]),
            "std": float(evaluation["std"]),
            "median": float(evaluation["median"]),
            "mean_fe_term": float(mean_fe_term) if isinstance(mean_fe_term, (int, float)) and math.isfinite(float(mean_fe_term)) else None,
            "std_fe_term": float(std_fe_term) if isinstance(std_fe_term, (int, float)) and math.isfinite(float(std_fe_term)) else None,
            "median_fe_term": float(median_fe_term) if isinstance(median_fe_term, (int, float)) and math.isfinite(float(median_fe_term)) else None,
            "valid_runs": int(evaluation["valid_runs"]),
            "requested_runs": int(evaluation["requested_runs"]),
            "fe_budget": int(evaluation["fe_budget"]),
            "score_definition": "CEC terminal error followed by mean FEterm for internal candidate comparison",
        }
