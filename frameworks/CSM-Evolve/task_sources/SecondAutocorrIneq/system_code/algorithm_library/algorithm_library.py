# Generic algorithm library with filename-length handling
import json
import logging
import re
import hashlib
from datetime import datetime
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)
import os


class AlgorithmLibrary:
    """Core algorithm-library class"""

    def __init__(self, library_path: str = "algorithm_library"):
        self.library_path = library_path
        self._setup_paths()
        self._ensure_directories()
        self._init_data_stores()

    def _setup_paths(self):
        self.algorithm_profiles_path = os.path.join(self.library_path, "algorithm_profiles.json")
        self.algorithms_path = os.path.join(self.library_path, "algorithms")
        self.algorithm_names_path = os.path.join(self.library_path, "algorithm_names.json")
        self.eliminated_path = os.path.join(self.library_path, "eliminated_algorithms")
        self.eliminated_profiles_path = os.path.join(self.library_path, "eliminated_profiles.json")
        self.eliminated_names_path = os.path.join(self.library_path, "eliminated_names.json")

    def _ensure_directories(self):
        directories = [self.algorithms_path, self.eliminated_path]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

    def validate_library_state(self) -> Dict:
        try:
            algorithm_names = self.get_algorithm_names()
            profiles = self.load_algorithm_profile()
            eliminated_names = self.get_eliminated_names()
            eliminated_profiles = self.load_eliminated_profiles()
            missing_files = []
            corrupted_files = []
            for algo_name in algorithm_names:
                file_path = self._get_algorithm_file_path(algo_name)
                if not os.path.exists(file_path):
                    missing_files.append(algo_name)
                else:
                    try:
                        code = self.get_algorithm_code(algo_name)
                        if not code:
                            corrupted_files.append(algo_name)
                        else:
                            compile(code, file_path, "exec")
                    except:
                        corrupted_files.append(algo_name)
            missing_profiles = [name for name in algorithm_names if name not in profiles]
            incomplete_profiles = []
            for algo_name, profile in profiles.items():
                required_fields = ['algorithm_name', 'algorithm_type', 'core_idea', 'characteristics']
                if not all(field in profile and profile[field] for field in required_fields):
                    incomplete_profiles.append(algo_name)
            missing_eliminated_profiles = [name for name in eliminated_names if name not in eliminated_profiles]
            eliminated_file_issues = []
            for algo_name in eliminated_names:
                file_path = os.path.join(self.eliminated_path, f"{self._normalize_filename(algo_name)}.py")
                if not os.path.exists(file_path):
                    eliminated_file_issues.append(algo_name)
            auto_fixed_count = 0
            for algo_name in missing_files:
                self.remove_algorithm_name(algo_name)
                auto_fixed_count += 1
            status = {
                "algorithm_count": len(algorithm_names),
                "profile_count": len(profiles),
                "eliminated_count": len(eliminated_names),
                "missing_files": missing_files,
                "corrupted_files": corrupted_files,
                "missing_profiles": missing_profiles,
                "incomplete_profiles": incomplete_profiles,
                "missing_eliminated_profiles": missing_eliminated_profiles,
                "eliminated_file_issues": eliminated_file_issues,
                "auto_fixed_count": auto_fixed_count,
                "is_consistent": (len(missing_files) == 0 and
                                  len(corrupted_files) == 0 and
                                  len(missing_profiles) == 0 and
                                  len(missing_eliminated_profiles) == 0),
                "coverage_rate": len(profiles) / len(algorithm_names) if algorithm_names else 0.0
            }
            return status
        except Exception as e:
            logger.error(f"Failed to validate algorithm-library state: {e}")
            return {"error": str(e), "is_consistent": False}

    def _init_data_stores(self):
        self._init_algorithm_names()
        self._init_eliminated_names()
        self._init_profiles()

    def _init_algorithm_names(self):
        if not os.path.exists(self.algorithm_names_path):
            algorithm_names = self._scan_algorithm_files()
            self._save_algorithm_names(algorithm_names)
            logger.info(f"Initialized algorithm-name library with {len(algorithm_names)} algorithms")

    def _init_eliminated_names(self):
        if not os.path.exists(self.eliminated_names_path):
            self._save_eliminated_names([])

    def _init_profiles(self):
        if not os.path.exists(self.algorithm_profiles_path):
            self.save_algorithm_profile({})
        if not os.path.exists(self.eliminated_profiles_path):
            self.save_eliminated_profiles({})

    # ================ Filename normalization with a length limit ================
    def _normalize_filename(self, algorithm_name: str, max_length: int = 100) -> str:
        """
        Convert an algorithm name to a safe filename and limit its total length to avoid operating-system limits.
        Parameters:
            algorithm_name: Original algorithm name.
            max_length: Maximum filename length, excluding the extension.
        Returns:
            A safe filename that meets the length limit.
        """
        if not algorithm_name or not isinstance(algorithm_name, str):
            return "unknown_algorithm"

        # 1. Replace invalid characters
        normalized = re.sub(r'[\\/*?:"<>|]', "_", algorithm_name)
        # 2. Collapse repeated whitespace and underscores into one underscore
        normalized = re.sub(r'[\s_]+', '_', normalized)
        # 3. Trim leading and trailing underscores
        normalized = normalized.strip('_')

        if not normalized:
            return "unnamed_algorithm"

        # 4. If the name exceeds the limit, truncate it and append a hash to preserve uniqueness
        if len(normalized) > max_length:
            # Generate an eight-character hexadecimal hash of the original name
            hash_suffix = hashlib.md5(algorithm_name.encode('utf-8')).hexdigest()[:8]
            # Reserve max_length - 1 character for the underscore and 8 characters for the hash
            truncated = normalized[:max_length - 9]  # Reserve space for the underscore and hash
            normalized = f"{truncated}_{hash_suffix}"

        return normalized
    # ============================================================

    def _get_algorithm_file_path(self, algorithm_name: str) -> str:
        normalized_name = self._normalize_filename(algorithm_name)
        return os.path.join(self.algorithms_path, f"{normalized_name}.py")

    def algorithm_exists(self, algorithm_name: str) -> bool:
        if not algorithm_name:
            return False
        file_path = self._get_algorithm_file_path(algorithm_name)
        return os.path.exists(file_path)

    def get_algorithm_code(self, algorithm_name: str) -> str:
        if not algorithm_name:
            return ""
        file_path = self._get_algorithm_file_path(algorithm_name)
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except Exception as e:
                logger.error(f"Failed to read algorithm code {algorithm_name}: {e}")
        return ""

    def save_algorithm_code(self, algorithm_name: str, code: str) -> bool:
        if not algorithm_name or not code:
            return False
        file_path = self._get_algorithm_file_path(algorithm_name)
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(code)
            self._add_algorithm_name(algorithm_name)
            return True
        except Exception as e:
            logger.error(f"Failed to save algorithm code {algorithm_name}: {e}")
            return False

    def _add_algorithm_name(self, algorithm_name: str):
        current_names = self.get_algorithm_names()
        if algorithm_name not in current_names:
            current_names.append(algorithm_name)
            self._save_algorithm_names(current_names)

    def remove_algorithm_name(self, algorithm_name: str):
        current_names = self.get_algorithm_names()
        if algorithm_name in current_names:
            current_names.remove(algorithm_name)
            self._save_algorithm_names(current_names)

    def get_algorithm_names(self) -> List[str]:
        try:
            if os.path.exists(self.algorithm_names_path):
                with open(self.algorithm_names_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read the algorithm-name library: {e}")
        return self._scan_algorithm_files()

    def _scan_algorithm_files(self) -> List[str]:
        files = []
        try:
            for f in os.listdir(self.algorithms_path):
                if f.endswith('.py') and f != 'algorithm_library.py':
                    files.append(f.replace('.py', ''))
        except Exception as e:
            logger.error(f"Failed to scan algorithm files: {e}")
        return files

    def _save_algorithm_names(self, algorithm_names: List[str]):
        try:
            with open(self.algorithm_names_path, 'w', encoding='utf-8') as f:
                json.dump(algorithm_names, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save the algorithm-name library: {e}")

    def delete_algorithm(self, algorithm_name: str) -> bool:
        if not algorithm_name:
            return False
        file_path = self._get_algorithm_file_path(algorithm_name)
        success = True
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
            self.remove_algorithm_name(algorithm_name)
            self._remove_algorithm_profile(algorithm_name)
            return success
        except Exception as e:
            logger.error(f"Failed to delete algorithm {algorithm_name}: {e}")
            return False

    def _remove_algorithm_profile(self, algorithm_name: str) -> bool:
        try:
            profiles = self.load_algorithm_profile()
            if algorithm_name in profiles:
                del profiles[algorithm_name]
                self.save_algorithm_profile(profiles)
                return True
        except Exception as e:
            logger.error(f"Failed to remove the profile for algorithm {algorithm_name}: {e}")
        return False

    def save_to_eliminated(self, algorithm_name: str, code: str, profile: dict,
                           elimination_reason: str, old_performance: float,
                           new_algorithm_name: str = "") -> bool:
        if not algorithm_name or not code:
            return False
        try:
            eliminated_profile = {
                **profile,
                "elimination_reason": elimination_reason,
                "old_performance": old_performance,
                "elimination_timestamp": self._get_timestamp(),
                "replaced_by": new_algorithm_name if new_algorithm_name else "unknown",
                "original_name": algorithm_name
            }
            normalized_name = self._normalize_filename(algorithm_name)
            eliminated_code_path = os.path.join(self.eliminated_path, f"{normalized_name}.py")
            with open(eliminated_code_path, 'w', encoding='utf-8') as f:
                f.write(code)
            eliminated_profiles = self.load_eliminated_profiles()
            eliminated_profiles[algorithm_name] = eliminated_profile
            self.save_eliminated_profiles(eliminated_profiles)
            self._add_eliminated_name(algorithm_name)
            return True
        except Exception as e:
            logger.error(f"Failed to save {algorithm_name} to the eliminated-algorithm library: {e}")
            return False

    def _add_eliminated_name(self, algorithm_name: str):
        current_names = self.get_eliminated_names()
        if algorithm_name not in current_names:
            current_names.append(algorithm_name)
            self._save_eliminated_names(current_names)

    def get_eliminated_names(self) -> List[str]:
        try:
            if os.path.exists(self.eliminated_names_path):
                with open(self.eliminated_names_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read the eliminated-algorithm name list: {e}")
        return []

    def _save_eliminated_names(self, eliminated_names: List[str]):
        try:
            with open(self.eliminated_names_path, 'w', encoding='utf-8') as f:
                json.dump(eliminated_names, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save the eliminated-algorithm name list: {e}")

    def load_eliminated_profiles(self) -> Dict:
        try:
            if os.path.exists(self.eliminated_profiles_path):
                with open(self.eliminated_profiles_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load eliminated-algorithm profiles: {e}")
        return {}

    def save_eliminated_profiles(self, profiles: Dict):
        try:
            with open(self.eliminated_profiles_path, 'w', encoding='utf-8') as f:
                json.dump(profiles, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save eliminated-algorithm profiles: {e}")

    def load_algorithm_profile(self) -> Dict:
        try:
            if os.path.exists(self.algorithm_profiles_path):
                with open(self.algorithm_profiles_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load algorithm profiles: {e}")
        return {}

    def save_algorithm_profile(self, profiles: Dict):
        try:
            with open(self.algorithm_profiles_path, 'w', encoding='utf-8') as f:
                json.dump(profiles, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save algorithm profiles: {e}")

    def _get_timestamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def get_algorithm_sequence(self, algorithm_name: str) -> Optional[List[float]]:
        """
        Get the best sequence associated with an algorithm
        Read the sequence from its file
        """
        if not algorithm_name:
            return None

        # Read the sequence from its file
        seq_file_path = self._get_sequence_file_path(algorithm_name)
        if os.path.exists(seq_file_path):
            try:
                with open(seq_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    sequence = data.get('sequence', [])
                    if sequence and isinstance(sequence, list):
                        logger.debug(f"Loaded the sequence from its file: {algorithm_name}")
                        return sequence
            except Exception as e:
                logger.debug(f"Failed to read the sequence file {algorithm_name}: {e}")

        return None

    def _get_sequence_file_path(self, algorithm_name: str) -> str:
        """Get the sequence-file path"""
        normalized_name = self._normalize_filename(algorithm_name)
        seq_dir = os.path.join(self.library_path, "sequences")
        os.makedirs(seq_dir, exist_ok=True)
        return os.path.join(seq_dir, f"{normalized_name}_sequence.json")

    def save_algorithm_sequence(self, algorithm_name: str, sequence: List[float]) -> bool:
        """
        Save the best sequence associated with an algorithm
        Cache the sequence to avoid repeated evaluations
        """
        if not algorithm_name or not sequence:
            return False

        try:
            seq_file_path = self._get_sequence_file_path(algorithm_name)
            data = {
                "algorithm_name": algorithm_name,
                "sequence": sequence,
                "timestamp": self._get_timestamp(),
                "length": len(sequence)
            }
            with open(seq_file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.debug(f"Saved the algorithm sequence: {algorithm_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to save the algorithm sequence {algorithm_name}: {e}")
            return False
