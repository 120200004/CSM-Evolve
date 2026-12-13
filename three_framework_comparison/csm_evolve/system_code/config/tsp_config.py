"""TSP task configuration."""

import json
import os
from pathlib import Path
from copy import deepcopy
from typing import Dict

LLM_BASE_URL = "https://ai.ctaigw.cn/v1"
LLM_API_KEY = os.environ.get("TAIGW_API_KEY", "")
PHASE0_MODEL = os.environ.get("COMPARISON_MODEL", "")
PHASE1_MODEL = PHASE0_MODEL
PHASE2_MODEL = PHASE0_MODEL
PROFILE_MODEL = PHASE0_MODEL

ABLATION_GENERATIONS = 15
ABLATION_EVALUATION_RUNS = 5
ABLATION_MAX_LIBRARY_SIZE = 20


def _config_dir() -> Path:
    return Path(__file__).resolve().parent


def _project_root() -> Path:
    return _config_dir().parent


def _load_initial_algorithm_names() -> list[str]:
    path = _project_root().parent / "initial_algorithm_library" / "algorithm_names.json"
    with path.open("r", encoding="utf-8") as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not names:
        raise ValueError(f"Invalid initial algorithm library index: {path}")
    return [str(name) for name in names if str(name).strip()]


def _build_phase_configs(
    phase0_max_tokens: int,
    phase0_temperature: float,
    phase0_top_p: float,
    phase1_max_tokens: int,
    phase1_temperature: float,
    phase1_top_p: float,
    phase2_max_tokens: int,
    phase2_temperature: float,
    phase2_top_p: float,
) -> Dict:
    return {
        "phase0_diagnosis": {
            "llm_base_url": LLM_BASE_URL,
            "llm_model": PHASE0_MODEL,
            "llm_api_key": LLM_API_KEY,
            "llm_max_tokens": phase0_max_tokens,
            "llm_temperature": phase0_temperature,
            "llm_top_p": phase0_top_p,
            "llm_stream": False,
            "llm_timeout": 600,
        },
        "phase1_strategy": {
            "llm_base_url": LLM_BASE_URL,
            "llm_model": PHASE1_MODEL,
            "llm_api_key": LLM_API_KEY,
            "llm_max_tokens": phase1_max_tokens,
            "llm_temperature": phase1_temperature,
            "llm_top_p": phase1_top_p,
            "llm_stream": False,
            "llm_timeout": 600,
        },
        "phase2_generation": {
            "llm_base_url": LLM_BASE_URL,
            "llm_model": PHASE2_MODEL,
            "llm_api_key": LLM_API_KEY,
            "llm_max_tokens": phase2_max_tokens,
            "llm_temperature": phase2_temperature,
            "llm_top_p": phase2_top_p,
            "llm_stream": False,
            "llm_timeout": 600,
        },
    }


_ABLATION_VARIANTS = frozenset({
    "full_system",
    "no_phase0",
    "no_phase1",
    "no_crossover",
    "no_mutation",
    "no_greedy",
})


def _shared_phase_configs() -> Dict:
    return _build_phase_configs(
        phase0_max_tokens=16384,
        phase0_temperature=0.20,
        phase0_top_p=0.75,
        phase1_max_tokens=16384,
        phase1_temperature=0.20,
        phase1_top_p=0.75,
        phase2_max_tokens=16384,
        phase2_temperature=0.20,
        phase2_top_p=0.75,
    )


def _phase_configs_for_variant(variant: str) -> Dict:
    if variant not in _ABLATION_VARIANTS:
        raise ValueError(f"Unknown phase-config variant: {variant}")
    return _shared_phase_configs()


def _profile_generation_config(variant: str) -> Dict:
    if variant not in _ABLATION_VARIANTS:
        raise ValueError(f"Unknown profile-generation variant: {variant}")
    return {
        "profile_llm_base_url": LLM_BASE_URL,
        "profile_llm_model": PROFILE_MODEL,
        "profile_llm_api_key": LLM_API_KEY,
        "profile_llm_max_tokens": 3584,
        "profile_llm_temperature": 0.20,
        "profile_llm_top_p": 0.75,
        "profile_llm_stream": False,
        "profile_llm_timeout": 600,
    }


PHASE2_CODE_REGENERATION_ATTEMPTS = 2


def get_tsp_config() -> Dict:
    """Return the effective TSP framework configuration."""
    return {
        "save_dir": os.environ.get("COMPARISON_LOG_DIR", str(_config_dir().parents[4] / "outputs/three_framework_comparison/search/csm_evolve")),
        "log_level": "INFO",
        "tsp_file": os.environ.get(
            "CSM_EVOLVE_TSP_FILE", str(Path(os.environ.get("TSPLIB_DATA_ROOT", str(_config_dir().parents[4] / "data/raw/tsplib"))) / "tsp225.tsp")
        ),
        "generations": 1 if os.environ.get("COMPARISON_SMOKE") == "1" else 30,
        "max_retries": 1,

        "llm_logging": {
            "enabled": True,
            "log_dir": "llm_logs",
            "save_prompts": True,
            "save_responses": True,
            "save_token_counts": True,
            "save_raw_json": True,
        },

        "performance_thresholds": {
            "crossover_improvement": 0,
            "innovation_improvement": 0,
            "greedy_improvement": 0,
        },

        "initial_evaluation_runs": 1,
        "evaluation_runs": 3,
        "evaluation_seeds": list(range(20261001, 20261004)),
        "solver_iterations": 1000,
        "evaluation_timeout_seconds": 600,
        "max_library_size": 30,
        "initial_algorithm_library_path": str(
            (_project_root().parent / "initial_algorithm_library").resolve()
        ),
        "phase2_code_regeneration_attempts": PHASE2_CODE_REGENERATION_ATTEMPTS,
        "initial_algorithm_names": _load_initial_algorithm_names(),

        "ablation": {
            "enable_phase0": True,
            "enable_phase1": True,
            "enable_crossover": True,
            "enable_mutation": True,
            "enable_greedy": True,
        },

        "phase_configs": _phase_configs_for_variant("full_system"),

        **_profile_generation_config("full_system"),
    }


def get_ablation_variants() -> Dict[str, Dict]:
    """Return the six component-removal configurations."""
    full = {
        "enable_phase0": True,
        "enable_phase1": True,
        "enable_crossover": True,
        "enable_mutation": True,
        "enable_greedy": True,
    }
    return {
        "full_system": {"label": "Full system", "ablation": deepcopy(full), "line_style": "-"},
        "no_phase0": {
            "label": "No Phase 0 diagnosis",
            "ablation": {**full, "enable_phase0": False},
            "line_style": "--",
        },
        "no_phase1": {
            "label": "No Phase 1 planning",
            "ablation": {**full, "enable_phase1": False},
            "line_style": "--",
        },
        "no_crossover": {
            "label": "No crossover",
            "ablation": {**full, "enable_crossover": False},
            "line_style": "--",
        },
        "no_mutation": {
            "label": "No mutation",
            "ablation": {**full, "enable_mutation": False},
            "line_style": "--",
        },
        "no_greedy": {
            "label": "No greedy",
            "ablation": {**full, "enable_greedy": False},
            "line_style": "--",
        },
    }


def get_ablation_config(variant: str, run_index: int, save_root: str = "ablation_results") -> Dict:
    """Return an isolated configuration for one variant/run."""
    variants = get_ablation_variants()
    if variant not in variants:
        raise ValueError(f"Unknown ablation variant: {variant}")

    config = deepcopy(get_tsp_config())
    config["ablation"] = deepcopy(variants[variant]["ablation"])
    config["save_dir"] = f"{save_root}/{variant}/run_{run_index:02d}"
    config["generations"] = ABLATION_GENERATIONS
    config["initial_evaluation_runs"] = ABLATION_EVALUATION_RUNS
    config["evaluation_runs"] = ABLATION_EVALUATION_RUNS
    config["max_library_size"] = ABLATION_MAX_LIBRARY_SIZE
    config["experiment_label"] = variants[variant]["label"]
    config["ablation_variant"] = variant
    config["ablation_run_index"] = run_index
    config["phase_configs"] = _phase_configs_for_variant(variant)
    config["phase2_code_regeneration_attempts"] = PHASE2_CODE_REGENERATION_ATTEMPTS
    config.update(_profile_generation_config(variant))
    return config
