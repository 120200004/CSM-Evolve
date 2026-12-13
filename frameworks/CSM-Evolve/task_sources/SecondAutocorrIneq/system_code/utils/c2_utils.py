# c2_utils.py - Utilities for the Second Autocorrelation Inequality task
import json
import logging
import os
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
    log_file = os.path.join(log_dir, f"c2_evolution_{timestamp}.log")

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
            if field not in phase_config:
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
def initialize_algorithm_library(code_llm_client, profile_llm_client, config):
    """Evaluate the run's seed library, then initialize its algorithm profiles."""
    from algorithm_library.algorithm_library import AlgorithmLibrary
    from algorithm_library.manager import AlgorithmLibraryManager
    from algorithm_library.profile_generator import AlgorithmProfileGenerator

    library = AlgorithmLibrary(config["library_path"])
    manager = AlgorithmLibraryManager(library, code_llm_client, profile_llm_client, config)
    profile_generator = AlgorithmProfileGenerator(profile_llm_client, library.library_path)
    profile_generator.initialize_algorithm_profiles()
    manager.check_library_integrity()
    return library, manager


# ---------- Response parser ----------
class ResponseParser:
    """Extract a JSON object without editing its string values."""

    @staticmethod
    def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
        if not isinstance(response, str):
            return None
        decoder = json.JSONDecoder()
        for index, character in enumerate(response):
            if character != "{":
                continue
            try:
                result, _ = decoder.raw_decode(response, index)
            except json.JSONDecodeError:
                continue
            if isinstance(result, dict):
                return result
        return None

    @staticmethod
    def extract_json_from_response_three_phase(response: str) -> Optional[Dict]:
        return ResponseParser.extract_json_from_response(response)
