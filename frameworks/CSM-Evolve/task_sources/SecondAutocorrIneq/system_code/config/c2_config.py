import os
# c2_config.py - Second Autocorrelation Inequality (C2 maximization)
from typing import Dict

def get_c2_config() -> Dict:
    """Return the CSM-Evolve configuration for the second autocorrelation task."""
    algorithm_library_config = {
        "library_path": "algorithm_library",
        "save_dir": "c2_results",
        "llm_logging": {
            "enabled": True,
            "log_dir": "llm_logs",
        },
        "performance_thresholds": {
            "crossover_improvement": 0.00,
            "innovation_improvement": 0.00,
            "greedy_improvement": 0.00,
        },
        "evaluation_runs": 3,
        "max_library_size": 30,
    }

    # Second Autocorrelation Inequality task settings (C2 maximization).
    c2_specific_config = {
        "target_value": 0.962,             # reference target for C2
        "generations": 30,
        "max_retries": 1,
        "phase_configs": {
            "phase0_diagnosis": {
                "llm_base_url": os.environ.get("CSM_EVOLVE_LLM_BASE_URL", "https://ai.ctaigw.cn/v1"),
                "llm_model": "deepseek-v4-flash",
                "llm_api_key": os.environ.get("CSM_EVOLVE_API_KEY", ""),
                "llm_max_tokens": 8192,
                "llm_temperature": 0.7,
                "llm_top_p": 1.0,
                "llm_stream": False,
                "llm_timeout": 300,
                "llm_enable_thinking": True,
            },
            "phase1_selection": {
                "llm_base_url": os.environ.get("CSM_EVOLVE_LLM_BASE_URL", "https://ai.ctaigw.cn/v1"),
                "llm_model": "deepseek-v4-flash",
                "llm_api_key": os.environ.get("CSM_EVOLVE_API_KEY", ""),
                "llm_max_tokens": 8192,
                "llm_temperature": 0.7,
                "llm_top_p": 1.0,
                "llm_stream": False,
                "llm_timeout": 300,
                "llm_enable_thinking": True
            },
            "phase2_generation": {
                "llm_base_url": os.environ.get("CSM_EVOLVE_LLM_BASE_URL", "https://ai.ctaigw.cn/v1"),
                "llm_model": "deepseek-v4-flash",
                "llm_api_key": os.environ.get("CSM_EVOLVE_API_KEY", ""),
                "llm_max_tokens": 8192,
                "llm_temperature": 0.7,
                "llm_top_p": 1.0,
                "llm_stream": False,
                "llm_timeout": 300,
                "llm_enable_thinking": True,
            }
        },
        "profile_llm_base_url": os.environ.get("CSM_EVOLVE_LLM_BASE_URL", "https://ai.ctaigw.cn/v1"),
        "profile_llm_model": "deepseek-v4-flash",
        "profile_llm_api_key": os.environ.get("CSM_EVOLVE_API_KEY", ""),
        "profile_llm_max_tokens": 8192,
        "profile_llm_temperature": 0.7,
        "profile_llm_top_p": 1.0,
        "profile_llm_stream": False,
        "profile_llm_timeout": 300,
        "llm_enable_thinking": False,
        # Optional external guidance; the default mutation design follows the actual stage-0 evidence.
        "user_guided_mutation": {"enabled": False},
        "map_elites_bins": {
            "code_complexity": [0, 25, 60, 120, 250, float("inf")],
            "algorithm_family": ["optimization_based", "heuristic", "hybrid", "other"],
            "integration_strategy": ["serial", "parallel", "embedded", "cross_algorithm", "adaptive"]
        },
        "island_specialization": {
            0: {"focus": "balanced_hybrid", "mutation_rate": 0.1, "archive_size": 25},
            1: {"focus": "algorithm_exploration", "mutation_rate": 0.15, "archive_size": 20},
            2: {"focus": "quality_refinement", "mutation_rate": 0.08, "archive_size": 15}
        },
        "log_level": "INFO",
    }

    config = {**algorithm_library_config, **c2_specific_config}
    return config
