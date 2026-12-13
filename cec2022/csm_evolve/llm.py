from __future__ import annotations

import csv
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from csm_evolve.prompts import REFINEMENT_TASK_IDS


logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, config: dict[str, Any], *, function_id: int | None = None):
        self.config = config
        self.refinement = function_id in REFINEMENT_TASK_IDS
        self.generation = 0
        self.log_enabled = False
        self.log_dir = Path("llm_logs")
        self._last_request_time = 0.0

    def configure_logging(self, log_dir: str | Path) -> None:
        self.log_enabled = True
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def set_generation(self, generation: int) -> None:
        self.generation = int(generation)

    @staticmethod
    def _phase_name(stage: str) -> str:
        return {
            "diagnosis": "phase0_diagnosis",
            "strategy": "phase1_strategy",
            "code": "phase2_generation",
            "profile": "profile_generation",
        }.get(stage, stage)

    @staticmethod
    def _attempt_number(track: str) -> int:
        match = re.search(r"_attempt_(\d+)$", track)
        if match:
            return int(match.group(1))
        return 2 if track.endswith("_retry") else 1

    @staticmethod
    def _total_attempts(stage: str) -> int:
        return 3 if stage in {"diagnosis", "strategy"} else 2

    def _redact_text(self, value: Any) -> str:
        text = str(value)
        replacements = [
            (self.config.get("api_key", ""), "[REDACTED_LLM_API_KEY]"),
            (self.config.get("base_url", ""), "[REDACTED_LLM_BASE_URL]"),
            *[(model, "[REDACTED_LLM_MODEL]") for model in self.config.get("models", {}).values()],
        ]
        for original, replacement in replacements:
            if original:
                text = text.replace(str(original), replacement)
        return text

    def _log_llm_request(
        self,
        stage: str,
        track: str,
        prompt: str,
        response_content: str,
        response_json: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if not self.log_enabled:
            return
        try:
            phase = self._phase_name(stage)
            generation_dir = self.log_dir / f"generation_{self.generation:03d}"
            phase_dir = generation_dir / phase
            phase_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log_filename = f"llm_{phase}_gen{self.generation:03d}_att{self._attempt_number(track)}_{timestamp}.txt"
            log_path = phase_dir / log_filename

            usage = response_json.get("usage", {}) if isinstance(response_json, dict) else {}
            input_tokens = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0
            output_tokens = usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0
            total_tokens = usage.get("total_tokens", 0) if isinstance(usage, dict) else 0
            response_text = self._redact_text(response_content)
            prompt_text = self._redact_text(prompt)
            error_text = self._redact_text(error) if error else ""
            elapsed = self._last_request_time

            lines = [
                "=" * 80,
                "LLM Request Log",
                f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}",
                f"client_type: {phase}",
                f"phase: {phase}",
                f"generation: {self.generation}",
                f"attempt: {self._attempt_number(track)}/{self._total_attempts(stage)}",
                "=" * 80,
                "",
            ]
            lines.extend([
                "[Token Usage]",
                f"prompt_tokens: {input_tokens}",
                f"completion_tokens: {output_tokens}",
                f"total_tokens: {total_tokens}",
                "",
                "[Prompt]", "=" * 40, prompt_text, "=" * 40, "",
            ])
            if error_text:
                lines.extend(["[Error]", "=" * 40, error_text, "=" * 40, ""])
            else:
                lines.extend(["[Response]", "=" * 40, response_text, "=" * 40, ""])
            lines.extend([
                "",
                "=" * 80,
                "[Summary]",
                f"prompt_chars: {len(prompt_text)}",
                f"response_chars: {len(response_text)}",
                f"elapsed_seconds: {elapsed:.2f}",
                f"success: {not bool(error_text)}",
                "=" * 80,
            ])
            log_path.write_text("\n".join(lines), encoding="utf-8")

            csv_path = self.log_dir / "llm_request_summary.csv"
            fieldnames = [
                "time", "generation", "phase", "attempt", "prompt_tokens",
                "completion_tokens", "total_tokens", "prompt_chars", "response_chars",
                "elapsed_seconds", "success", "error", "log_file",
            ]
            csv_exists = csv_path.exists() and csv_path.stat().st_size > 0
            with csv_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                if not csv_exists:
                    writer.writeheader()
                writer.writerow({
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "generation": self.generation,
                    "phase": phase,
                    "attempt": f"{self._attempt_number(track)}/{self._total_attempts(stage)}",
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "prompt_chars": len(prompt_text),
                    "response_chars": len(response_text),
                    "elapsed_seconds": f"{elapsed:.2f}",
                    "success": not bool(error_text),
                    "error": error_text,
                    "log_file": str(log_path),
                })
        except Exception as exc:
            logger.warning("Failed to write LLM request log: %s", type(exc).__name__)

    def complete(self, stage: str, prompt: str, *, track: str = "") -> str:
        model = self.config["models"][stage]
        request_settings = self._request_settings(stage, track)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": self._system_prompt(stage, track, refinement=self.refinement)},
                {"role": "user", "content": prompt},
            ],
            "temperature": request_settings["temperature"],
            "top_p": request_settings["top_p"],
            "max_tokens": request_settings["max_tokens"],
            "stream": False,
        }
        if self.config.get("enable_thinking") is not None:
            payload["enable_thinking"] = bool(self.config["enable_thinking"])
        headers = {"Content-Type": "application/json"}
        if self.config.get("api_key"):
            headers["Authorization"] = f"Bearer {self.config['api_key']}"
        request_started = time.perf_counter()
        response_json: dict[str, Any] = {}
        response_content = ""
        try:
            response = requests.post(
                self.config["base_url"].rstrip("/") + "/chat/completions",
                headers=headers,
                json=payload,
                timeout=request_settings["timeout_seconds"],
            )
            self._last_request_time = time.perf_counter() - request_started
            response.raise_for_status()
            response_json = response.json()
            choice = response_json["choices"][0]
            response_content = str(choice["message"].get("content", "") or "")
            if choice.get("finish_reason") == "length":
                raise ValueError("response was truncated at the output limit")
            if not response_content.strip():
                raise ValueError("response was empty")
            self._log_llm_request(stage, track, prompt, response_content, response_json)
            return response_content
        except ValueError as exc:
            self._last_request_time = time.perf_counter() - request_started
            self._log_llm_request(stage, track, prompt, response_content, response_json, str(exc))
            raise RuntimeError(f"stage request failed: {stage}: {exc}") from exc
        except Exception as exc:
            self._last_request_time = time.perf_counter() - request_started
            self._log_llm_request(stage, track, prompt, response_content, response_json, str(exc))
            # Do not expose endpoint, request parameters, credentials, or raw
            # provider errors through a persisted exception or run record.
            raise RuntimeError(f"stage request failed: {stage}") from exc

    def _request_settings(self, stage: str, track: str) -> dict[str, Any]:
        defaults = {
            "temperature": 0.7,
            "top_p": 1.0,
            "max_tokens": 8192,
            "timeout_seconds": {"diagnosis": 240, "strategy": 360, "code": 420, "profile": 300}[stage],
        }
        overrides = self.config.get("request_settings", {}).get(stage, {})
        defaults.update({key: overrides[key] for key in defaults if key in overrides})
        tracks = self.config.get("request_settings", {}).get("tracks", {})
        path_overrides = tracks.get(track, {})
        if not path_overrides and track.endswith("_retry"):
            path_overrides = tracks.get(track[:-len("_retry")], {})
        if not path_overrides:
            attempt = re.fullmatch(r"(.+)_attempt_(\d+)", track)
            if attempt and int(attempt.group(2)) > 1:
                path_overrides = tracks.get(f"{attempt.group(1)}_attempt_1", {})
        defaults.update({key: path_overrides[key] for key in defaults if key in path_overrides})
        defaults["timeout_seconds"] = max(30, int(defaults["timeout_seconds"]))
        defaults["max_tokens"] = max(256, int(defaults["max_tokens"]))
        return defaults

    @staticmethod
    def _system_prompt(stage: str, track: str = "", *, refinement: bool = False) -> str:
        if not refinement:
            if stage == "code" and track.startswith("greedy_"):
                return (
                    "Check the supplied improvement target against the current-best source. Make one bounded "
                    "refinement only when it maps to concrete code; otherwise preserve valid baseline behavior. "
                    "Follow the supplied runtime contract, interface, and output format."
                )
            if stage == "diagnosis":
                return (
                    "Use only supplied descriptions, measurements, and history. Separate observations from hypotheses. "
                    "Do not claim source access, select parents, design strategies, or write code. Return the requested "
                    "JSON object only."
                )
            if track == "crossover_strategy":
                return (
                    "Design one source-grounded fusion with the fixed primary as its backbone and one complementary "
                    "transfer. Do not choose parents or write code. Return the requested JSON object only."
                )
            if track == "mutation_strategy":
                return (
                    "Design one evidence-grounded independent optimizer around the supplied opportunity. Choose one "
                    "coherent mechanism, obey the supplied runtime contract, and do not copy the current best, fuse "
                    "parents, or write code. Return the requested JSON object only."
                )
        if stage == "code":
            if track.startswith("greedy_"):
                return (
                    "Use the supplied diagnostic findings and current-best source to make a task-relevant improvement. Verify "
                    "that the suggested target fits this source; when it does not, use the supplied evidence to "
                    "choose a better-supported improvement rather than changing code arbitrarily or preserving the "
                    "baseline by default. Prioritize correctness, robustness, and solution quality; efficiency is "
                    "secondary. Follow the runtime contract, interface, and output format."
                )
            return (
                "Implement the supplied optimizer design as a complete black-box algorithm. Preserve its specified "
                "mechanisms, follow the runtime contract, interface and output format, and do not redesign it. "
                "Return only the requested implementation format; do not include analysis or extra commentary."
            )
        if stage == "profile":
            return (
                "Describe only mechanisms and behavior supported by the source code. Keep task fit as an inference "
                "and measured performance separate. Return the requested JSON object only."
            )
        if stage == "diagnosis":
            return (
                "Use only supplied descriptions, measurements, and history. Separate observations from hypotheses. "
                "Do not claim source access, select parents, or write code. Provide evidence-based "
                "improvement advice for crossover fusion, mutation bottlenecks, and greedy refinement; do not treat "
                "examples as an exhaustive list. Return the requested JSON object only."
            )
        if track == "crossover_parent_recommendation" or (refinement and track == "crossover_parent_recommendation_retry"):
            if refinement:
                return (
                    "Select one eligible complementary algorithm for the fixed primary using the supplied task, "
                    "descriptions, and measurements to seek better solution quality. Return the requested JSON object only."
                )
            return (
                "Select one eligible complementary algorithm for the fixed primary using the supplied task, "
                "descriptions, and measurements. Do not use an unsupplied diagnosis or design a fusion or write code. "
                "Return the requested JSON object only."
            )
        if refinement and track in {"crossover_strategy", "crossover_strategy_retry"}:
            return (
                "Design a task-specific, source-grounded fusion using the supplied diagnostic findings and both selected "
                "parents. Choose compatible behaviors and their integration based on evidence; do not force a fixed "
                "component count. Do not reselect parents or write code. Prioritize correctness and solution quality; "
                "efficiency is secondary. Return the requested JSON object only."
            )
        if refinement and track in {"mutation_strategy", "mutation_strategy_retry"}:
            return (
                "Design a task-specific independent optimizer from the supplied diagnostic findings and summarized "
                "algorithm evidence. Identify the bottleneck supported by evidence; do not limit it to "
                "examples or force a fixed mechanism count. Do not copy the current best, fuse parents, or write code. "
                "Prioritize correctness and solution quality; efficiency is secondary. Return the requested JSON object only."
            )
        return (
            "Perform only the requested strategy task using supplied evidence. Return the requested JSON object; "
            "do not write code or perform another path's role."
        )


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM response contains no JSON object")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response must be a JSON object")
    return value
