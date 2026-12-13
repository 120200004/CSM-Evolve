import csv
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import requests
from telemetry import assert_generic_prompt

logger = logging.getLogger(__name__)

CONFIG_ARTIFACT_KEYS = {
    "api_key",
    "authorization",
    "base_url",
    "max_tokens",
    "model",
    "stream",
    "temperature",
    "top_p",
}


def _redact_config_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _redact_config_fields(item)
            for key, item in value.items()
            if key.lower() not in CONFIG_ARTIFACT_KEYS
        }
    if isinstance(value, list):
        return [_redact_config_fields(item) for item in value]
    return value


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stream: bool,
        timeout: int,
        frequency_penalty: float,
        presence_penalty: float,
        top_k: int,
        repetition_penalty: float,
        typical_p: float,
        do_sample: bool,
        encoder_repetition_penalty: float,
        length_penalty: float,
        client_type: str = "code_generation",
        early_stopping: Optional[bool] = None,
        num_beams: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
        diversity_penalty: Optional[float] = None,
        bad_words_ids: Optional[list] = None,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.stream = stream
        self.timeout = timeout
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.typical_p = typical_p
        self.do_sample = do_sample
        self.encoder_repetition_penalty = encoder_repetition_penalty
        self.length_penalty = length_penalty
        self.client_type = client_type
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.diversity_penalty = diversity_penalty
        self.bad_words_ids = bad_words_ids or []
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = enable_thinking

        self.headers = {"Content-Type": "application/json"}
        if self.api_key:
            self.headers["Authorization"] = f"Bearer {self.api_key}"

        self.max_retries = self._get_phase_retry_config()
        self.retry_delay = 5
        self.transport_retries = 2

        self.phase_system_prompts = {
            "phase0_diagnosis": self._get_phase0_system_prompt(),
            "phase1_strategy": self._get_phase1_strategy_system_prompt(),
            "phase2_generation": self._get_phase2_system_prompt(),
            "profile_generation": self._get_profile_system_prompt(),
        }

        self.generation = 0
        self.phase = client_type
        self.log_enabled = True
        self.log_dir = "llm_logs"
        self.save_prompts = True
        self.save_responses = True
        self.save_token_counts = True
        self.save_raw_json = False
        self._last_request_time = 0.0

        logger.info("LLM client ready | phase=%s", client_type)

    def _redact_text(self, text: str) -> str:
        redacted = str(text)
        replacements = [
            (self.api_key, ""),
            (self.base_url, ""),
            (self.model, ""),
        ]
        for original, replacement in replacements:
            if original:
                redacted = redacted.replace(original, replacement)
        return redacted

    def _redact_artifact_value(self, value: Any) -> Any:
        value = _redact_config_fields(value)
        if isinstance(value, dict):
            return {key: self._redact_artifact_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact_artifact_value(item) for item in value]
        if isinstance(value, str):
            return self._redact_text(value)
        return value

    def _get_phase_retry_config(self) -> int:
        # One model request per logical framework step keeps ablation budgets equal.
        return 1

    def _log_llm_request(
        self,
        prompt: str,
        response_content: str,
        response_json: dict = None,
        error: str = None,
        attempt_num: int = 0,
        total_attempts: int = 1,
    ):
        if not self.log_enabled:
            return

        try:
            if error:
                error = self._redact_text(error)
            gen_dir = os.path.join(self.log_dir, f"generation_{self.generation:03d}")
            os.makedirs(gen_dir, exist_ok=True)
            phase_dir = os.path.join(gen_dir, self.phase)
            os.makedirs(phase_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log_filename = f"llm_{self.phase}_gen{self.generation:03d}_att{attempt_num}_{timestamp}.txt"
            log_filepath = os.path.join(phase_dir, log_filename)
            if getattr(self, "_last_request_payload", None):
                request_filename = f"request_{timestamp}.json"
                request_text = json.dumps(self._redact_artifact_value(self._last_request_payload), ensure_ascii=False, indent=2)
                if self.api_key:
                    request_text = request_text.replace(self.api_key, "[REDACTED_API_KEY]")
                with open(os.path.join(phase_dir, request_filename), "w", encoding="utf-8") as f:
                    f.write(request_text)

            input_tokens = 0
            output_tokens = 0
            total_tokens = 0
            if response_json and "usage" in response_json:
                usage = response_json["usage"]
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", 0)

            lines = [
                "=" * 80,
                "LLM Request Log",
                f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}",
                f"client_type: {self.client_type}",
                f"phase: {self.phase}",
                f"generation: {self.generation}",
                f"attempt: {attempt_num}/{total_attempts}",
                "=" * 80,
                "",
            ]

            if self.save_token_counts:
                lines.extend(
                    [
                        "[Token Usage]",
                        f"prompt_tokens: {input_tokens}",
                        f"completion_tokens: {output_tokens}",
                        f"total_tokens: {total_tokens}",
                        "",
                    ]
                )

            if self.save_prompts:
                lines.extend(["[Prompt]", "=" * 40, prompt, "=" * 40, ""])

            if error:
                lines.extend(["[Error]", "=" * 40, error, "=" * 40, ""])
            elif self.save_responses:
                lines.extend(["[Response]", "=" * 40, response_content, "=" * 40, ""])

            if response_json and self.save_raw_json:
                json_filename = f"llm_{self.phase}_gen{self.generation:03d}_att{attempt_num}_{timestamp}.json"
                json_filepath = os.path.join(phase_dir, json_filename)
                with open(json_filepath, "w", encoding="utf-8") as f:
                    json.dump(self._redact_artifact_value(response_json), f, ensure_ascii=False, indent=2)
                lines.append(f"raw_json_saved: {json_filename}")

            lines.extend(
                [
                    "",
                    "=" * 80,
                    "[Summary]",
                    f"prompt_chars: {len(prompt)}",
                    f"response_chars: {len(response_content)}",
                    f"elapsed_seconds: {self._last_request_time:.2f}",
                    f"success: {not bool(error)}",
                    "=" * 80,
                ]
            )

            with open(log_filepath, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            csv_path = os.path.join(self.log_dir, "llm_request_summary.csv")
            csv_exists = os.path.exists(csv_path)
            csv_has_header = csv_exists and os.path.getsize(csv_path) > 0
            fieldnames = [
                "time",
                "generation",
                "phase",
                "attempt",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_chars",
                "response_chars",
                "elapsed_seconds",
                "success",
                "error",
                "log_file",
            ]
            if csv_exists:
                with open(csv_path, "r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    existing_fields = reader.fieldnames or []
                    existing_rows = list(reader)
                if any(field in existing_fields for field in ("model", "temperature", "max_tokens")):
                    with open(csv_path, "w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in existing_rows:
                            writer.writerow({key: row.get(key, "") for key in fieldnames})
                    csv_has_header = True
            with open(csv_path, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames,
                )
                if not csv_has_header:
                    writer.writeheader()
                writer.writerow(
                    {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "generation": self.generation,
                        "phase": self.phase,
                        "attempt": f"{attempt_num}/{total_attempts}",
                        "prompt_tokens": input_tokens,
                        "completion_tokens": output_tokens,
                        "total_tokens": total_tokens,
                        "prompt_chars": len(prompt),
                        "response_chars": len(response_content),
                        "elapsed_seconds": f"{self._last_request_time:.2f}",
                        "success": not bool(error),
                        "error": error or "",
                        "log_file": log_filepath,
                    }
                )
        except Exception as e:
            logger.error("Failed to write LLM log: %s", e)

    def _get_phase0_system_prompt(self) -> str:
        return (
            "The task is symmetric Euclidean TSP: find a short closed tour visiting each city once. "
            "The solver receives a rounded integer distance matrix and must handle varying city counts and scales. "
            "Rank observed solver quality by mean closed-tour length across independent runs. "
            "Diagnose the supplied solver evidence. A score measured on one "
            "search instance does not establish transfer to other instances.\n"
            "Use only the supplied records and scores. Prioritize evidence linked to low mean tour length, "
            "valid output, and bounded runtime; distinguish fusion, structural innovation, and direct refinement opportunities. "
            "Do not select algorithms, design strategies, or write code.\n"
            "Return only one valid JSON object matching the requested schema."
        )

    def _get_phase1_strategy_system_prompt(self) -> str:
        return (
            "Design for symmetric Euclidean TSP on varying input sizes and distance scales. "
            "The goal is a reusable solver with low mean closed-tour length across independent runs, "
            "rather than a lucky single run.\n"
            "Perform the requested source-selection or strategy-design task using only the supplied evidence.\n"
            "For strategy tasks, produce one compact, implementable design with parameters derived from the input. "
            "Fusion combines complementary existing mechanisms, innovation changes the search structure, "
            "and greedy refinement makes one bounded improvement to the current best. Specify validity and runtime controls; do not write code.\n"
            "Return only the requested JSON; do not invent evidence or change the objective."
        )

    def _get_phase2_system_prompt(self) -> str:
        return (
            "Implement a reusable symmetric Euclidean TSP solver from the supplied strategy or solver evidence. "
            "Candidates are selected by mean closed-tour length across independent runs, "
            "so favor reliable quality across runs over a single lucky outcome. "
            "Derive city count and distance scale from the input matrix; never encode an instance "
            "name, fixed tour, coordinate pattern, or stored answer.\n"
            "Return exactly one complete response with these two identity lines before the block:\n"
            "Algorithm name: <concise snake_case name>\n"
            "Algorithm description: <one concise description>\n"
            "Then include exactly one EVOLVE-BLOCK containing a complete solve_tsp(dist_matrix, iterations).\n"
            "Use the supplied iterations budget as a maximum (1000 during evaluation); early stopping is allowed when converged. "
            "Return only a valid permutation. Fully implement every helper and branch, use finite real-valued "
            "arithmetic with safe small-n boundaries. Define every helper, including the tour "
            "length function, before its first call; never call a local name before its definition."
        )

    def _get_profile_system_prompt(self) -> str:
        return (
            "You create concise TSP algorithm profiles from code and measured behavior.\n"
            "Return accurate, practical, structured profile information for source comparison."
        )

    def generate_code(self, prompt: str, stream: bool = False) -> str:
        for attempt in range(self.max_retries):
            current_attempt = attempt + 1
            try:
                payload = self._build_optimized_payload(prompt, stream)
                assert_generic_prompt(payload["messages"])
                self._last_request_payload = payload
                response = None
                response_json = {}
                content = ""
                transport_error = ""

                for transport_attempt in range(1, self.transport_retries + 1):
                    logger.info(
                        "%s request start | attempt=%s/%s | transport_try=%s/%s",
                        self.client_type,
                        current_attempt,
                        self.max_retries,
                        transport_attempt,
                        self.transport_retries,
                    )
                    request_start = time.time()
                    try:
                        response = requests.post(
                            url=f"{self.base_url}/chat/completions",
                            json=payload,
                            headers=self.headers,
                            timeout=self.timeout,
                            stream=stream or self.stream,
                        )
                        self._last_request_time = time.time() - request_start
                        logger.info(
                            "%s response | seconds=%.2f | status=%s",
                            self.client_type,
                            self._last_request_time,
                            response.status_code,
                        )
                        response.raise_for_status()
                        transport_error = ""
                        break
                    except requests.exceptions.Timeout:
                        self._last_request_time = time.time() - request_start
                        transport_error = "request timeout"
                        self._log_llm_request(
                            prompt,
                            "",
                            None,
                            error=f"{transport_error} | transport_try={transport_attempt}/{self.transport_retries}",
                            attempt_num=current_attempt,
                            total_attempts=self.max_retries,
                        )
                        if transport_attempt < self.transport_retries:
                            logger.info(
                                "%s transport retry scheduled | reason=timeout | transport_try=%s/%s",
                                self.client_type,
                                transport_attempt,
                                self.transport_retries,
                            )
                            time.sleep(min(2 * transport_attempt, 5))
                            continue
                        raise
                    except requests.exceptions.RequestException as e:
                        self._last_request_time = time.time() - request_start
                        transport_error = self._redact_text(f"request failed: {e}")
                        self._log_llm_request(
                            prompt,
                            "",
                            None,
                            error=f"{transport_error} | transport_try={transport_attempt}/{self.transport_retries}",
                            attempt_num=current_attempt,
                            total_attempts=self.max_retries,
                        )
                        if response is not None and response.status_code in (400, 401, 403, 404):
                            raise
                        if transport_attempt < self.transport_retries:
                            logger.info(
                                "%s transport retry scheduled | reason=%s | transport_try=%s/%s",
                                self.client_type,
                                self._redact_text(str(e)),
                                transport_attempt,
                                self.transport_retries,
                            )
                            time.sleep(min(2 * transport_attempt, 5))
                            continue
                        raise

                if stream or self.stream:
                    content = self._process_stream_response(response)
                else:
                    content, response_json = self._process_normal_response(response)

                if content and content.strip():
                    content = self._post_process_content(content)
                    self._log_llm_request(
                        prompt,
                        content,
                        response_json,
                        attempt_num=current_attempt,
                        total_attempts=self.max_retries,
                    )
                    return content

                self._log_llm_request(
                    prompt,
                    "",
                    None,
                    error="empty LLM response",
                    attempt_num=current_attempt,
                    total_attempts=self.max_retries,
                )
                logger.info("%s returned an empty response for the logical attempt", self.client_type)
            except requests.exceptions.Timeout:
                self._log_llm_request(
                    prompt,
                    "",
                    None,
                    error="request timeout",
                    attempt_num=current_attempt,
                    total_attempts=self.max_retries,
                )
                logger.error("%s timeout | attempt=%s/%s", self.client_type, current_attempt, self.max_retries)
            except requests.exceptions.RequestException as e:
                redacted_error = self._redact_text(str(e))
                self._log_llm_request(
                    prompt,
                    "",
                    None,
                    error=f"request failed: {redacted_error}",
                    attempt_num=current_attempt,
                    total_attempts=self.max_retries,
                )
                logger.error("%s request failed | error=%s", self.client_type, redacted_error)
            except (KeyError, json.JSONDecodeError) as e:
                redacted_error = self._redact_text(str(e))
                self._log_llm_request(
                    prompt,
                    "",
                    None,
                    error=f"response parse failed: {redacted_error}",
                    attempt_num=current_attempt,
                    total_attempts=self.max_retries,
                )
                logger.error("%s response parse failed | error=%s", self.client_type, redacted_error)
            except Exception as e:
                redacted_error = self._redact_text(str(e))
                self._log_llm_request(
                    prompt,
                    "",
                    None,
                    error=f"unexpected error: {redacted_error}",
                    attempt_num=current_attempt,
                    total_attempts=self.max_retries,
                )
                logger.error("%s unexpected error | error=%s", self.client_type, redacted_error)

            if attempt < self.max_retries - 1:
                time.sleep(self.retry_delay * (attempt + 1))

        self._log_llm_request(
            prompt,
            "",
            None,
            error=f"all {self.max_retries} attempts failed",
            attempt_num=self.max_retries,
            total_attempts=self.max_retries,
        )
        logger.error("%s failed after %s attempts", self.client_type, self.max_retries)
        return ""

    def _build_optimized_payload(self, prompt: str, stream: bool) -> Dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._get_optimized_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": stream or self.stream,
            "enable_thinking": False,
        }

        return payload

    def _apply_phase_specific_parameters(self, payload: Dict):
        if self.client_type == "phase0_diagnosis":
            if self.early_stopping is None:
                payload["early_stopping"] = True
            if self.num_beams is None:
                payload["num_beams"] = 4
            if self.no_repeat_ngram_size is None:
                payload["no_repeat_ngram_size"] = 3
        elif self.client_type == "phase1_strategy":
            if self.early_stopping is None:
                payload["early_stopping"] = False
            if self.num_beams is None:
                payload["num_beams"] = 3
            if self.diversity_penalty is None:
                payload["diversity_penalty"] = 0.2
        elif self.client_type == "phase2_generation":
            if self.early_stopping is None:
                payload["early_stopping"] = True
            if self.num_beams is None:
                payload["num_beams"] = 5
            if self.no_repeat_ngram_size is None:
                payload["no_repeat_ngram_size"] = 4

    def _get_optimized_system_prompt(self) -> str:
        phase_prompt = self.phase_system_prompts.get(self.client_type)
        if phase_prompt:
            return phase_prompt
        if self.client_type == "code_generation":
            return "You generate executable Python for TSP. Return only the requested content."
        return "You return concise structured TSP analysis content only."

    def _process_normal_response(self, response: requests.Response) -> Tuple[str, dict]:
        try:
            response_json = response.json()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "%s raw response: %s",
                    self.client_type,
                    json.dumps(self._redact_artifact_value(response_json), ensure_ascii=False),
                )

            choices = response_json.get("choices") or []
            if not choices:
                logger.error("%s response missing choices field", self.client_type)
                return "", response_json

            choice = choices[0]
            if isinstance(choice.get("message"), dict):
                content = (choice["message"].get("content") or "").strip()
            elif "text" in choice:
                content = (choice.get("text") or "").strip()
            elif isinstance(choice.get("delta"), dict):
                content = (choice["delta"].get("content") or "").strip()
            else:
                content = str(choice).strip()
            return content, response_json
        except Exception as e:
            logger.error("%s response parse failed: %s", self.client_type, e)
            return "", {}

    def _process_stream_response(self, response: requests.Response) -> str:
        full_content = ""
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8", errors="ignore")
                if not line_str.startswith("data: "):
                    continue
                data_str = line_str[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = data.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if isinstance(choice.get("delta"), dict) and "content" in choice["delta"]:
                    full_content += choice["delta"]["content"]
                elif "text" in choice:
                    full_content += choice["text"]
        except Exception as e:
            logger.error("%s stream parse failed: %s", self.client_type, self._redact_text(str(e)))
        return full_content.strip()

    def _post_process_content(self, content: str) -> str:
        original_content = content
        try:
            if self.client_type == "phase0_diagnosis":
                return self._ensure_json_format(content)
            if self.client_type == "phase2_generation":
                return self._clean_code_format(content)
            return content
        except Exception as e:
            logger.warning(
                "%s post-processing failed; using raw response | error=%s",
                self.client_type,
                self._redact_text(str(e)),
            )
            return original_content

    def _ensure_json_format(self, content: str) -> str:
        try:
            json.loads(content)
            return content
        except Exception:
            json_match = re.search(r"\{.*\}", content or "", re.DOTALL)
            if json_match:
                json_str = json_match.group()
                try:
                    json.loads(json_str)
                    logger.info("Extracted valid JSON from response")
                    return json_str
                except Exception:
                    pass
            logger.warning("Response is not valid JSON")
            return content

    def _clean_code_format(self, content: str) -> str:
        content = re.sub(r"```python\s*", "", content or "")
        content = re.sub(r"```\s*$", "", content)
        return content.strip()
