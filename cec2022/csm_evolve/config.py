from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from csm_evolve.benchmark import CEC2022_D10_MAX_FES, GLOBAL_OPTIMA, FUNCTION_NAMES


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "experiment.json"
LOCAL_ENV_PATH = PROJECT_ROOT / ".env.local"


def _read_local_env_value(name: str) -> str:
    """Read one local secret without modifying the process environment."""
    if not LOCAL_ENV_PATH.is_file():
        return ""
    for raw_line in LOCAL_ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip('"').strip("'")
    return ""


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    llm = config["llm"]
    llm["base_url"] = os.environ.get(
        llm["base_url_env"], llm["default_base_url"]
    )
    llm["api_key"] = os.environ.get(llm["api_key_env"], "") or _read_local_env_value(
        llm["api_key_env"]
    )
    llm["models"] = {
        key: os.environ.get(
            llm[f"{key}_model_env"], llm[f"default_{key}_model"]
        )
        for key in ("diagnosis", "strategy", "code", "profile")
    }
    return config


def validate_config(
    config: dict[str, Any],
    *,
    require_run_settings: bool = True,
    require_api_key: bool = True,
) -> list[str]:
    errors: list[str] = []
    problems = config.get("problems", [])
    function_ids = [item.get("function_id") for item in problems if isinstance(item, dict)]
    if len(problems) != 12 or sorted(function_ids) != list(range(1, 13)):
        errors.append("Configure each CEC2022 function F1-F12 exactly once.")
    for problem in problems:
        if not isinstance(problem, dict):
            errors.append("Each configured problem must be a JSON object.")
            continue
        function_id = problem.get("function_id")
        if problem.get("suite") != "CEC2022" or problem.get("dimension") != 10:
            errors.append(f"CEC2022 F{function_id} must use the D=10 suite configuration.")
        if function_id in GLOBAL_OPTIMA:
            if problem.get("global_optimum") != GLOBAL_OPTIMA[function_id]:
                errors.append(f"CEC2022 F{function_id} has an incorrect global optimum offset.")
            if problem.get("function_name") != FUNCTION_NAMES[function_id]:
                errors.append(f"CEC2022 F{function_id} has an incorrect function name.")

    framework = config.get("framework", {})
    final = config.get("final_evaluation", {})
    if int(framework.get("iterations", 0)) != 30:
        errors.append("framework.iterations must be 30 for the requested CSM search.")
    if int(framework.get("candidate_runs", 0)) != 10:
        errors.append("framework.candidate_runs must be 10 for CSM search evaluation.")
    if framework.get("candidate_fe_budget") != CEC2022_D10_MAX_FES:
        errors.append(f"framework.candidate_fe_budget must be the CEC2022 D=10 standard of {CEC2022_D10_MAX_FES} FEs.")
    if int(framework.get("library_capacity", 0)) < 15:
        errors.append("framework.library_capacity must hold all 15 initial algorithms.")
    if int(framework.get("run_timeout_seconds", 0)) < 1:
        errors.append("framework.run_timeout_seconds must be positive.")
    names = config.get("initial_algorithm_names", [])
    if len(names) != 15 or len(set(names)) != 15:
        errors.append("The CSM initial algorithm library must contain 15 unique algorithms.")
    guidance = config.get("user_guidance_by_function", {})
    expected_guidance = {str(function_id) for function_id in range(1, 13)}
    if set(guidance) != expected_guidance:
        errors.append("Configure one task-specific user guidance entry for each CEC2022 function F1-F12.")
    llm = config.get("llm", {})
    models = llm.get("models", {})
    expected_model_keys = {"diagnosis", "strategy", "code", "profile"}
    if (
        set(models) != expected_model_keys
        or any(
            not isinstance(models.get(key), str) or not models[key].strip()
            for key in expected_model_keys
        )
        or len(set(models.values())) != 1
        or next(iter(models.values()), "") != "deepseek-v4-flash"
    ):
        errors.append("All CSM stages must use deepseek-v4-flash.")
    if llm.get("base_url") != llm.get("default_base_url"):
        errors.append("The LLM endpoint must match the configured endpoint shown for this experiment.")
    if require_run_settings:
        if not isinstance(framework.get("candidate_fe_budget"), int) or framework["candidate_fe_budget"] <= 0:
            errors.append("Set framework.candidate_fe_budget before starting the CSM search.")
        if final.get("fe_budget") != CEC2022_D10_MAX_FES:
            errors.append(f"final_evaluation.fe_budget must be the CEC2022 D=10 standard of {CEC2022_D10_MAX_FES} FEs.")
        if int(final.get("runs", 0)) != 30:
            errors.append("final_evaluation.runs is set to the agreed CEC protocol of 30.")
        if int(final.get("run_timeout_seconds", 0)) < 1:
            errors.append("final_evaluation.run_timeout_seconds must be positive.")
        if require_api_key and not config.get("llm", {}).get("api_key"):
            errors.append("Set the API key in the configured environment variable before starting the search.")
    return errors
