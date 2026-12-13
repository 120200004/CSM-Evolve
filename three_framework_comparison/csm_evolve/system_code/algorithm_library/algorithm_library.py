import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, List

logger = logging.getLogger(__name__)


class AlgorithmLibrary:
    """File-backed store for active and eliminated algorithms."""

    def __init__(self, library_path: str = "algorithm_library"):
        self.library_path = library_path
        self.algorithm_profiles_path = os.path.join(self.library_path, "algorithm_profiles.json")
        self.algorithm_names_path = os.path.join(self.library_path, "algorithm_names.json")
        self.algorithms_path = os.path.join(self.library_path, "algorithms")
        self.eliminated_path = os.path.join(self.library_path, "eliminated_algorithms")
        self.eliminated_profiles_path = os.path.join(self.library_path, "eliminated_profiles.json")
        self.eliminated_names_path = os.path.join(self.library_path, "eliminated_names.json")
        self._ensure_directories()
        self._init_data_stores()

    def _ensure_directories(self) -> None:
        for path in (self.algorithms_path, self.eliminated_path):
            os.makedirs(path, exist_ok=True)

    def _init_data_stores(self) -> None:
        if not os.path.exists(self.algorithm_names_path):
            self._save_algorithm_names(self._scan_algorithm_files())
        if not os.path.exists(self.eliminated_names_path):
            self._save_eliminated_names([])
        if not os.path.exists(self.algorithm_profiles_path):
            self.save_algorithm_profile({})
        if not os.path.exists(self.eliminated_profiles_path):
            self.save_eliminated_profiles({})

    def _read_json(self, path: str, default):
        if not os.path.exists(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception as exc:
            logger.warning("JSON load failed | path=%s | error=%s", path, exc)
            return default

    def _write_json(self, path: str, payload) -> bool:
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            return True
        except Exception as exc:
            logger.error("JSON save failed | path=%s | error=%s", path, exc)
            return False

    def _normalize_filename(self, algorithm_name: str) -> str:
        if not isinstance(algorithm_name, str) or not algorithm_name.strip():
            return "unknown_algorithm"
        normalized = re.sub(r'[\\/*?:"<>|]', "_", algorithm_name.strip())
        normalized = re.sub(r"[\s_]+", "_", normalized).strip("_")
        return normalized or "unnamed_algorithm"

    def _get_algorithm_file_path(self, algorithm_name: str) -> str:
        return os.path.join(self.algorithms_path, f"{self._normalize_filename(algorithm_name)}.py")

    def _get_eliminated_file_path(self, algorithm_name: str) -> str:
        return os.path.join(self.eliminated_path, f"{self._normalize_filename(algorithm_name)}.py")

    def _scan_algorithm_files(self) -> List[str]:
        if not os.path.isdir(self.algorithms_path):
            return []
        names: List[str] = []
        for filename in os.listdir(self.algorithms_path):
            if filename.endswith(".py"):
                names.append(filename[:-3])
        names.sort()
        return names

    def get_algorithm_names(self) -> List[str]:
        names = self._read_json(self.algorithm_names_path, None)
        if isinstance(names, list):
            return names
        names = self._scan_algorithm_files()
        self._save_algorithm_names(names)
        return names

    def _save_algorithm_names(self, algorithm_names: List[str]) -> bool:
        unique_names = []
        seen = set()
        for name in algorithm_names:
            if isinstance(name, str) and name not in seen:
                unique_names.append(name)
                seen.add(name)
        return self._write_json(self.algorithm_names_path, unique_names)

    def add_algorithm_name(self, algorithm_name: str) -> None:
        names = self.get_algorithm_names()
        if algorithm_name not in names:
            names.append(algorithm_name)
            self._save_algorithm_names(names)

    def remove_algorithm_name(self, algorithm_name: str) -> None:
        names = self.get_algorithm_names()
        if algorithm_name in names:
            names.remove(algorithm_name)
            self._save_algorithm_names(names)

    def algorithm_exists(self, algorithm_name: str) -> bool:
        return bool(algorithm_name) and os.path.exists(self._get_algorithm_file_path(algorithm_name))

    def get_algorithm_code(self, algorithm_name: str) -> str:
        if not algorithm_name:
            return ""
        path = self._get_algorithm_file_path(algorithm_name)
        if not os.path.exists(path):
            return ""
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return handle.read()
        except Exception as exc:
            logger.error("Algorithm read failed | algorithm=%s | error=%s", algorithm_name, exc)
            return ""

    def save_algorithm_code(self, algorithm_name: str, code: str) -> bool:
        if not algorithm_name or not code:
            logger.error("Algorithm save rejected | reason=empty_name_or_code")
            return False
        try:
            compile(code, "<string>", "exec")
        except Exception as exc:
            logger.error("Algorithm save rejected | algorithm=%s | error=%s", algorithm_name, exc)
            return False
        path = self._get_algorithm_file_path(algorithm_name)
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(code)
            self.add_algorithm_name(algorithm_name)
            return True
        except Exception as exc:
            logger.error("Algorithm write failed | algorithm=%s | error=%s", algorithm_name, exc)
            return False

    def delete_algorithm(self, algorithm_name: str) -> bool:
        if not algorithm_name:
            return False
        success = True
        path = self._get_algorithm_file_path(algorithm_name)
        try:
            if os.path.exists(path):
                os.remove(path)
            self.remove_algorithm_name(algorithm_name)
            self._remove_algorithm_profile(algorithm_name)
            return success
        except Exception as exc:
            logger.error("Algorithm delete failed | algorithm=%s | error=%s", algorithm_name, exc)
            return False

    def _remove_algorithm_profile(self, algorithm_name: str) -> bool:
        profiles = self.load_algorithm_profile()
        if algorithm_name not in profiles:
            return False
        del profiles[algorithm_name]
        return self.save_algorithm_profile(profiles)

    def load_algorithm_profile(self) -> Dict:
        profiles = self._read_json(self.algorithm_profiles_path, {})
        return profiles if isinstance(profiles, dict) else {}

    def save_algorithm_profile(self, profiles: Dict) -> bool:
        return self._write_json(self.algorithm_profiles_path, profiles or {})

    def get_algorithm_profile(self, algorithm_name: str) -> Dict:
        return self.load_algorithm_profile().get(algorithm_name, {})

    def update_algorithm_profile(self, algorithm_name: str, updated_profile: Dict) -> bool:
        profiles = self.load_algorithm_profile()
        profiles[algorithm_name] = updated_profile
        return self.save_algorithm_profile(profiles)

    def get_eliminated_names(self) -> List[str]:
        names = self._read_json(self.eliminated_names_path, [])
        return names if isinstance(names, list) else []

    def _save_eliminated_names(self, eliminated_names: List[str]) -> bool:
        unique_names = []
        seen = set()
        for name in eliminated_names:
            if isinstance(name, str) and name not in seen:
                unique_names.append(name)
                seen.add(name)
        return self._write_json(self.eliminated_names_path, unique_names)

    def _add_eliminated_name(self, algorithm_name: str) -> None:
        names = self.get_eliminated_names()
        if algorithm_name not in names:
            names.append(algorithm_name)
            self._save_eliminated_names(names)

    def load_eliminated_profiles(self) -> Dict:
        profiles = self._read_json(self.eliminated_profiles_path, {})
        return profiles if isinstance(profiles, dict) else {}

    def save_eliminated_profiles(self, profiles: Dict) -> bool:
        return self._write_json(self.eliminated_profiles_path, profiles or {})

    def save_to_eliminated(
        self,
        algorithm_name: str,
        code: str,
        profile: dict,
        elimination_reason: str,
        old_performance: float,
        new_algorithm_name: str = "",
    ) -> bool:
        if not algorithm_name or not code:
            logger.error("Eliminated save rejected | reason=empty_name_or_code")
            return False
        try:
            with open(self._get_eliminated_file_path(algorithm_name), "w", encoding="utf-8") as handle:
                handle.write(code)
            eliminated_profiles = self.load_eliminated_profiles()
            eliminated_profiles[algorithm_name] = {
                **(profile or {}),
                "code": code,
                "original_name": algorithm_name,
                "replaced_by": new_algorithm_name or "unknown",
                "old_performance": old_performance,
                "elimination_reason": elimination_reason,
                "elimination_timestamp": self._get_timestamp(),
            }
            if not self.save_eliminated_profiles(eliminated_profiles):
                return False
            self._add_eliminated_name(algorithm_name)
            return True
        except Exception as exc:
            logger.error("Eliminated save failed | algorithm=%s | error=%s", algorithm_name, exc)
            return False

    def _get_timestamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
