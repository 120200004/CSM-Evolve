# LLM client used by the CSM-Evolve task runner.
import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

import requests

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str, max_tokens: int, temperature: float, top_p: float,
                 stream: bool, timeout: int, frequency_penalty: float, presence_penalty: float, top_k: int,
                 repetition_penalty: float, typical_p: float, do_sample: bool, encoder_repetition_penalty: float,
                 length_penalty: float, client_type: str = "code_generation",
                 early_stopping: Optional[bool] = None, num_beams: Optional[int] = None,
                 no_repeat_ngram_size: Optional[int] = None, diversity_penalty: Optional[float] = None,
                 bad_words_ids: Optional[list] = None,
                 reasoning_effort: Optional[str] = None,
                 enable_thinking: Optional[bool] = None):
        self.base_url = base_url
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
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = enable_thinking
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.diversity_penalty = diversity_penalty
        self.bad_words_ids = bad_words_ids or []
        self.headers = {"Content-Type": "application/json"}
        if self.api_key:
            self.headers["Authorization"] = f"Bearer {self.api_key}"
        self.max_retries = self._get_phase_retry_config()
        self.retry_delay = 5
        self.phase_system_prompts = {
            "phase0_diagnosis": self._get_phase0_system_prompt(),
            "phase1_selection": self._get_phase1_system_prompt(),
            "phase2_generation": self._get_phase2_system_prompt(),
            "profile_generation": self._get_profile_system_prompt()
        }
        self.generation = 0
        self.phase = client_type
        self.attempt = 0
        self.log_enabled = True
        self.log_dir = "llm_logs"
        self._last_request_time = 0.0
        logger.info(f"Initialized {client_type} LLM client: model={model}, temperature={temperature}, max_tokens={max_tokens}")

    def _get_phase_retry_config(self) -> int:
        retry_config = {
            "phase0_diagnosis": 1,
            "phase1_selection": 1,
            "phase2_generation": 1,
            "profile_generation": 1
        }
        return retry_config.get(self.client_type, 3)

    def _log_llm_request(self, prompt: str, response_content: str, response_json: dict = None,
                         error: str = None, attempt_num: int = 0, total_attempts: int = 1):
        if not self.log_enabled:
            return
        try:
            gen_dir = os.path.join(self.log_dir, f"generation_{self.generation:03d}")
            os.makedirs(gen_dir, exist_ok=True)
            phase_dir = os.path.join(gen_dir, f"{self.phase}")
            os.makedirs(phase_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log_filename = f"llm_{self.phase}_gen{self.generation:03d}_att{attempt_num}_{timestamp}.txt"
            log_filepath = os.path.join(phase_dir, log_filename)
            input_tokens = 0
            output_tokens = 0
            total_tokens = 0
            if response_json and "usage" in response_json:
                usage = response_json["usage"]
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", 0)
            log_content = [
                "=" * 80,
                f"LLM request details",
                f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}",
                f"Model: {self.model}",
                f"Client type: {self.client_type}",
                f"Phase: {self.phase}",
                f"Generation: {self.generation}",
                f"Attempt: {attempt_num}/{total_attempts}",
                f"Temperature: {self.temperature}",
                f"max_tokens: {self.max_tokens}",
                "=" * 80,
                "",
                "Token statistics",
                f"Input tokens: {input_tokens}",
                f"Output tokens: {output_tokens}",
                f"Total tokens: {total_tokens}",
                "",
                "Input prompt",
                "=" * 40,
                prompt,
                "=" * 40,
                ""
            ]
            if error:
                log_content.extend([
                    "Error details",
                    "=" * 40,
                    error,
                    "=" * 40,
                    ""
                ])
            else:
                log_content.extend([
                    "LLM response",
                    "=" * 40,
                    response_content,
                    "=" * 40,
                    ""
                ])
                if response_json:
                    try:
                        json_filename = f"llm_{self.phase}_gen{self.generation:03d}_att{attempt_num}_{timestamp}.json"
                        json_filepath = os.path.join(phase_dir, json_filename)
                        with open(json_filepath, "w", encoding="utf-8") as f:
                            json.dump(response_json, f, ensure_ascii=False, indent=2)
                        log_content.append(f"Raw JSON response saved to: {json_filename}")
                    except Exception as e:
                        log_content.append(f"Failed to save JSON response: {str(e)}")
            log_content.extend([
                "",
                "=" * 80,
                "Metadata summary",
                f"Prompt length: {len(prompt)} characters",
                f"Response length: {len(response_content)} characters",
                f"Streaming enabled: {self.stream}",
                f"Request duration: {self._last_request_time:.2f} seconds",
                f"Succeeded: {'yes' if not error else 'no'}",
                "=" * 80
            ])
            with open(log_filepath, "w", encoding="utf-8") as f:
                f.write("\n".join(log_content))
            logger.info(f"LLM request log saved: {log_filepath} (input: {input_tokens} tokens, output: {output_tokens} tokens)")
        except Exception as e:
            logger.error(f"Failed to write the LLM request log: {e}")

    def _get_phase0_system_prompt(self) -> str:
        return """Analyze only the task data and algorithm-library evidence supplied in the user message.
Identify evidenced strengths, weaknesses, parameter patterns, failure modes, and concrete design opportunities for n=14, d=3.
Return exactly the JSON schema requested by the user message. Use evidence from the message and do not invent results."""

    def _get_phase1_system_prompt(self) -> str:
        return """Design one implementable algorithm strategy from the task definition, selected algorithms, and evidence in the user message.
Respect the supplied crossover or mutation JSON schema and state concrete, feasible choices that aim to improve the n=14, d=3 objective.
Return exactly the JSON schema requested by the user message."""

    def _get_phase2_system_prompt(self) -> str:
        return """Implement the algorithm described in the user message as a complete executable Python program.
Prioritize correct behavior, valid output, and a lower n=14, d=3 objective; account for runtime. Preserve the required callable interface and avoid undefined names.
Return exactly the requested code format."""

    def _get_profile_system_prompt(self) -> str:
        return """You are an algorithm analyst who creates accurate, comprehensive algorithm profiles.

Core requirements:
1. **Accuracy**: Describe characteristics supported by the supplied code; report measured performance only if measurements are supplied.
2. **Coverage**: Address algorithm type, complexity, strengths, and weaknesses.
3. **Practical value**: Provide information useful for algorithm selection and improvement.
4. **Consistency**: Use a consistent profile format and level of detail.

Generate a professional, accurate profile that can inform algorithm selection."""

    def generate_code(self, prompt: str, stream: bool = False) -> str:
        for attempt in range(self.max_retries):
            current_attempt = attempt + 1
            try:
                payload = self._build_optimized_payload(prompt, stream)
                logger.info(f"{self.client_type} request started (model: {self.model}, attempt: {current_attempt}/{self.max_retries})")
                api_endpoint = f"{self.base_url}/chat/completions"
                request_start = time.time()
                response = requests.post(
                    url=api_endpoint,
                    json=payload,
                    headers=self.headers,
                    timeout=self.timeout,
                    stream=stream or self.stream
                )
                response_time = time.time() - request_start
                self._last_request_time = response_time
                logger.info(f"{self.client_type} response time: {response_time:.2f} s; status code: {response.status_code}")
                response.raise_for_status()
                if stream or self.stream:
                    content = self._process_stream_response(response)
                    response_json = {}
                else:
                    content, response_json = self._process_normal_response(response)
                if content and content.strip():
                    logger.info(f"{self.client_type} generation completed; output length: {len(content)} characters")
                    self._log_llm_request(prompt, content, response_json,
                                          attempt_num=current_attempt, total_attempts=self.max_retries)
                    content = self._post_process_content(content)
                    return content
                else:
                    logger.warning(f"{self.client_type} returned an empty response; retrying")
                    self._log_llm_request(prompt, "", None,
                                          error="LLM returned an empty response",
                                          attempt_num=current_attempt, total_attempts=self.max_retries)
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay * (attempt + 1))
                    continue
            except requests.exceptions.Timeout:
                logger.error(f"{self.client_type} request timed out (attempt {current_attempt}/{self.max_retries})")
                self._log_llm_request(prompt, "", None,
                                      error="Request timed out",
                                      attempt_num=current_attempt, total_attempts=self.max_retries)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 2))
                continue
            except requests.exceptions.RequestException as e:
                logger.error(f"{self.client_type} request failed (attempt {current_attempt}/{self.max_retries}): {str(e)}")
                self._log_llm_request(prompt, "", None,
                                      error=f"Request failed: {str(e)}",
                                      attempt_num=current_attempt, total_attempts=self.max_retries)
                if hasattr(e, 'response') and e.response is not None:
                    logger.error(f"Response status code: {e.response.status_code}")
                    try:
                        error_detail = e.response.json()
                        logger.error(f"Error details: {error_detail}")
                    except:
                        logger.error(f"Response content: {e.response.text[:200]}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                continue
            except (KeyError, json.JSONDecodeError) as e:
                logger.error(f"{self.client_type} response parsing failed: {str(e)}")
                self._log_llm_request(prompt, "", None,
                                      error=f"Response parsing failed: {str(e)}",
                                      attempt_num=current_attempt, total_attempts=self.max_retries)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                continue
            except Exception as e:
                logger.error(f"{self.client_type} encountered an unknown error: {str(e)}")
                self._log_llm_request(prompt, "", None,
                                      error=f"Unknown error: {str(e)}",
                                      attempt_num=current_attempt, total_attempts=self.max_retries)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                continue
        self._log_llm_request(prompt, "", None,
                              error=f"All {self.max_retries} attempts failed",
                              attempt_num=self.max_retries, total_attempts=self.max_retries)
        logger.error(f"{self.client_type} exhausted all retry attempts")
        return ""

    def _build_optimized_payload(self, prompt: str, stream: bool) -> Dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._get_optimized_system_prompt()},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": stream or self.stream,
        }
        self._apply_phase_specific_parameters(payload)
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.enable_thinking is not None:
            payload["enable_thinking"] = self.enable_thinking
        return {k: v for k, v in payload.items() if v is not None}

    def _apply_phase_specific_parameters(self, payload: Dict):
        if self.client_type == "phase0_diagnosis":
            if self.early_stopping is None:
                payload["early_stopping"] = True
            if self.num_beams is None:
                payload["num_beams"] = 4
            if self.no_repeat_ngram_size is None:
                payload["no_repeat_ngram_size"] = 3
        elif self.client_type == "phase1_selection":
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
            forbidden_terms = ["neural network", "transformer", "deep learning", "quantum computing", "attention mechanism", "spiking neural network"]
            if not self.bad_words_ids:
                payload["bad_words_ids"] = [[term] for term in forbidden_terms]

    def _get_optimized_system_prompt(self) -> str:
        phase_prompt = self.phase_system_prompts.get(self.client_type)
        if phase_prompt:
            return phase_prompt
        if self.client_type == "code_generation":
            if "reasoner" in self.model.lower():
                return "You are an algorithm optimization and reasoning expert. Analyze MinimizeMaxMinDist for 14 points in the unit cube, minimizing (d_max/d_min)^2. Reason step by step and generate high-quality Python solver code."
            return "You are an algorithm optimization expert. Generate high-quality Python solver code for MinimizeMaxMinDist with 14 points in the unit cube, minimizing (d_max/d_min)^2."
        return "You are an algorithm analyst. Analyze algorithms for MinimizeMaxMinDist with 14 points in the unit cube, minimizing (d_max/d_min)^2, and produce accurate profiles."

    def _process_normal_response(self, response: requests.Response) -> Tuple[str, dict]:
        try:
            response_json = response.json()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"{self.client_type} raw response: {json.dumps(response_json, ensure_ascii=False)[:500]}...")
            if "choices" in response_json and len(response_json["choices"]) > 0:
                choice = response_json["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    content = choice["message"]["content"].strip()
                elif "text" in choice:
                    content = choice["text"].strip()
                elif "delta" in choice and "content" in choice["delta"]:
                    content = choice["delta"]["content"].strip()
                else:
                    logger.warning(f"{self.client_type} returned a nonstandard response format; attempting direct extraction")
                    content = str(choice).strip()
            else:
                logger.error(f"{self.client_type} response has no choices field")
                return "", response_json
            return content, response_json
        except Exception as e:
            logger.error(f"{self.client_type} response processing failed: {e}")
            return "", {}

    def _process_stream_response(self, response: requests.Response) -> str:
        full_content = ""
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                line_str = line.decode('utf-8', errors='ignore')
                if line_str.startswith('data: '):
                    data_str = line_str[6:]
                    if data_str == '[DONE]':
                        break
                    try:
                        data = json.loads(data_str)
                        if "choices" in data and len(data["choices"]) > 0:
                            choice = data["choices"][0]
                            if "delta" in choice and "content" in choice["delta"]:
                                content = choice["delta"]["content"]
                                if self.client_type.startswith("phase"):
                                    print(content, end="", flush=True)
                                full_content += content
                            elif "text" in choice:
                                content = choice["text"]
                                if self.client_type.startswith("phase"):
                                    print(content, end="", flush=True)
                                full_content += content
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.error(f"{self.client_type} stream processing failed: {e}")
        return full_content.strip()

    def _post_process_content(self, content: str) -> str:
        if self.client_type == "phase0_diagnosis":
            content = self._ensure_json_format(content)
        elif self.client_type == "phase2_generation":
            content = self._clean_code_format(content)
        return content

    def _ensure_json_format(self, content: str) -> str:
        try:
            json.loads(content)
            return content
        except:
            import re
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                try:
                    json.loads(json_str)
                    logger.info("Extracted valid JSON from the response")
                    return json_str
                except:
                    pass
            logger.warning("Phase 0 response is not valid JSON")
            return content

    def _clean_code_format(self, content: str) -> str:
        import re
        content = re.sub(r'```python\s*', '', content)
        content = re.sub(r'```\s*$', '', content)
        content = content.strip()
        return content
