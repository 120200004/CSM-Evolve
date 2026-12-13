# c1_utils.py - Utilities for the First Autocorrelation Inequality task
import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, Optional, Any

from core.llm_client import LLMClient

logger = logging.getLogger(__name__)


# ---------- Logging setup ----------
def setup_logging(save_dir: str, log_level: str = "INFO") -> str:
    """Configure the logging system."""
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"c1_evolution_{timestamp}.log")

    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level))
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(getattr(logging, log_level))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level))

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return log_file


# ---------- Three-phase configuration ----------


def validate_phase_configs(config: Dict) -> bool:
    """Validate that the three-phase configuration is complete."""
    if "phase_configs" not in config:
        logger.error("The configuration is missing the phase_configs field.")
        return False
    phase_configs = config["phase_configs"]
    required_phases = ["phase0_diagnosis", "phase1_selection", "phase2_generation"]
    required_fields = [
        "llm_base_url", "llm_model", "llm_api_key", "llm_max_tokens",
        "llm_temperature", "llm_top_p", "llm_timeout"
    ]
    for phase in required_phases:
        if phase not in phase_configs:
            logger.error(f"Missing phase configuration: {phase}")
            return False
        phase_config = phase_configs[phase]
        for field in required_fields:
            if field not in phase_config or (field in {"llm_base_url", "llm_model"} and not phase_config[field]):
                logger.error(f"Phase {phase} is missing field: {field}")
                return False
    logger.info("Three-phase configuration validated.")
    return True


# ---------- LLM client creation ----------
def create_code_generation_client(config: Dict) -> LLMClient:
    """Create the code-generation client for Phase 2."""
    phase_configs = config.get("phase_configs", {})
    phase_config = phase_configs.get("phase2_generation", {})
    return LLMClient(
        base_url=phase_config.get("llm_base_url", config.get("llm_base_url", "")),
        model=phase_config.get("llm_model", config.get("llm_model", "")),
        api_key=phase_config.get("llm_api_key", config.get("llm_api_key", "")),
        max_tokens=phase_config.get("llm_max_tokens", 8192),
        temperature=phase_config.get("llm_temperature", 0.3),
        top_p=phase_config.get("llm_top_p", 0.9),
        stream=phase_config.get("llm_stream", False),
        timeout=phase_config.get("llm_timeout", 120),
        client_type="code_generation",
        enable_thinking=phase_config.get("llm_enable_thinking", None)
    )


def create_profile_generation_client(config: Dict) -> LLMClient:
    """Create the profile-generation client."""
    return LLMClient(
        base_url=config.get("profile_llm_base_url", ""),
        model=config.get("profile_llm_model", ""),
        api_key=config.get("profile_llm_api_key", ""),
        max_tokens=config.get("profile_llm_max_tokens", 4096),
        temperature=config.get("profile_llm_temperature", 0.1),
        top_p=config.get("profile_llm_top_p", 0.9),
        stream=config.get("profile_llm_stream", False),
        timeout=config.get("profile_llm_timeout", 60),
        client_type="profile_generation",
        enable_thinking=config.get("llm_enable_thinking", None)
    )


# ---------- Algorithm-library initialization ----------
def initialize_algorithm_library(code_llm_client, profile_llm_client,
                                 config: dict = None):
    """
    Initialize the algorithm library and manager for the First Autocorrelation Inequality task.
    Parameters:
        code_llm_client: LLM client used for code generation
        profile_llm_client: LLM client used for profile generation
        config: configuration dictionary
    """
    from algorithm_library.algorithm_library import AlgorithmLibrary
    from algorithm_library.manager import AlgorithmLibraryManager

    algorithm_library = AlgorithmLibrary(library_path=config.get("library_path", "algorithm_library") if config else "algorithm_library")

    library_manager = AlgorithmLibraryManager(
        algorithm_library,
        code_llm_client,
        profile_llm_client,
        config
    )

    from algorithm_library.profile_generator import AlgorithmProfileGenerator
    profile_generator = AlgorithmProfileGenerator(profile_llm_client, algorithm_library.library_path)
    profile_generator.initialize_algorithm_profiles()

    library_manager.check_library_integrity()
    logger.info("Algorithm library initialized; minimizing C1 using each returned sequence's length")
    return algorithm_library, library_manager

# ---------- Response parser ----------
class ResponseParser:
    """Unified parser for LLM responses."""

    @staticmethod
    def clean_response(response: str) -> str:
        """Remove only a complete Markdown fence, without changing JSON values."""
        if not response:
            return ""
        cleaned = response.strip()
        fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', cleaned, re.DOTALL | re.IGNORECASE)
        return fence.group(1).strip() if fence else cleaned

    @staticmethod
    def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
        """Extract a complete JSON object without editing its names or values."""
        if not response:
            return None
        cleaned = ResponseParser.clean_response(response)
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", cleaned):
            try:
                value, _ = decoder.raw_decode(cleaned, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        return None

    @staticmethod
    def extract_json_from_response_three_phase(response: str) -> Optional[Dict]:
        """JSON extraction for the three-phase workflow."""
        return ResponseParser.extract_json_from_response(response)
