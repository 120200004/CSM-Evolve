"""Configuration for the supported circle-packing instances."""

import os
from typing import Dict, Optional

def get_circle_config(num_circles: Optional[int] = None) -> Dict:
    """Return the CSM-Evolve configuration for circle packing."""

    if num_circles is None:
        num_circles = int(os.environ.get("CSM_EVOLVE_CIRCLE_N", "26"))
    if num_circles != 26:
        raise ValueError("This CSM-Evolve task is unit-square circle packing with n=26.")
    container_type = "square"

    # Shared framework and library settings.
    algorithm_library_config = {
        "library_path": "algorithm_library",
        "save_dir": "circle_results",
        "llm_logging": {
            "enabled": True,
            "log_dir": "llm_logs",
        },
        "min_performance_improvement": 0,
        "performance_thresholds": {
            "crossover_improvement": 0.00,
            "innovation_improvement": 0.00,
            "greedy_improvement": 0.00,
            "quality_improvement": 0.0,
            "innovation_score": 0.0,
            "user_guidance_alignment": 0
        },
        "evaluation_runs": 3,
        "evaluation_timeout": 600,                # seconds per solver process
        "quality_metrics": ["best_score", "mean_score", "success_rate", "convergence_rate"],
        "max_library_size": 30,
        "max_eliminated_algorithms": 20,
        "profile_update_interval": 1,
        "enable_auto_profile_generation": True,
        "enable_phase0_diagnosis": True,
        "enable_phase1_selection": True,
        "enable_phase2_generation": True,
        "enable_user_guidance": True,
        "innovation_naming_pattern": "innovative_{timestamp}_{hash}",
        "elimination_insight_count": 50,
        "performance_cache_size": 1000,
        "cache_max_age_minutes": 600,
        "convergence_threshold": 0.00,
        "stagnation_generations": 20,
        "max_code_length": 800,
        "max_name_generation_retries": 2,
        "backup_before_replacement": True,
        "enable_elimination_library": True,
        "elimination_analysis_enabled": True,
    }

    # Circle-packing task settings.
    circle_specific_config = {
        "region_size": 1.0,
        "circle_radius": None,                     # radius is optimized by the candidate algorithm
        "num_circles": num_circles,
        "container_type": container_type,
        "target_value": 2.6358627564136983,
        "use_file_data": False,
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
                "llm_frequency_penalty": 0.1,
                "llm_presence_penalty": 0.1,
                "llm_top_k": 10,
                "llm_repetition_penalty": 1.1,
                "llm_typical_p": 0.9,
                "llm_do_sample": False,
                "llm_encoder_repetition_penalty": 1.05,
                "llm_length_penalty": 1.0,
                "llm_early_stopping": True,
                "llm_num_beams": 1,
                "llm_no_repeat_ngram_size": 0,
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
                "llm_frequency_penalty": 0.05,
                "llm_presence_penalty": 0.05,
                "llm_top_k": 15,
                "llm_repetition_penalty": 1.05,
                "llm_typical_p": 0.95,
                "llm_do_sample": False,
                "llm_encoder_repetition_penalty": 1.02,
                "llm_length_penalty": 1.0,
                "llm_early_stopping": True,
                "llm_num_beams": 1,
                "llm_no_repeat_ngram_size": 0,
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
                "llm_frequency_penalty": 0.0,
                "llm_presence_penalty": 0.0,
                "llm_top_k": 20,
                "llm_repetition_penalty": 1.02,
                "llm_typical_p": 0.98,
                "llm_do_sample": True,
                "llm_encoder_repetition_penalty": 1.01,
                "llm_length_penalty": 1.0,
                "llm_early_stopping": True,
                "llm_num_beams": 1,
                "llm_no_repeat_ngram_size": 0,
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
        "profile_llm_frequency_penalty": 0.7,
        "profile_llm_presence_penalty": 0.5,
        "profile_llm_top_k": 20,
        "profile_llm_repetition_penalty": 1.15,
        "profile_llm_typical_p": 0.8,
        "profile_llm_do_sample": False,
        "profile_llm_encoder_repetition_penalty": 1.1,
        "profile_llm_length_penalty": 1.0,
        "llm_enable_thinking": True,
        "user_guided_mutation": {
            "enabled": True,
            "innovation_focus_areas": [
                f"Improve equal-circle packing for n={num_circles} in the configured {container_type} while preserving non-overlap and boundary constraints.",
                "Use position, radius, and swap perturbations with feasibility checks to explore alternative layouts."
            ],
            "specific_ideas": [
                "Compare feasible layouts using the sum of radii and retain only layouts satisfying the configured container constraints.",
                "Use multiple initial layouts and local position or radius adjustments when these operations preserve feasibility.",
                "Apply an explicit stopping rule and return circle centers, radii, and the score using the configured instance interface."
            ],
            "performance_targets": {
                "sum_radii": "Optimize the configured objective; no numeric target is specified.",
                "convergence_speed": "No convergence-speed target is specified.",
                "robustness": "No robustness target is specified."
            },
            "implementation_constraints": [
                "Keep the code at or below 800 lines",
                "Use no more than 20 parameters",
                "Keep the algorithm interpretable"
            ]
        },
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
        "convergence_control": {
            "max_stagnation_generations": 20,
            "improvement_threshold": 0.000,
            "diversity_threshold": 0.0
        },
        "log_level": "INFO",
    }

    # Merge shared and task-specific settings.
    config = {**algorithm_library_config, **circle_specific_config}
    return config
