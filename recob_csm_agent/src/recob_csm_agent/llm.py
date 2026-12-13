from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests


class LLMError(RuntimeError):
    pass


class LLMFatalError(RuntimeError):
    """Configuration or authorization failure that retrying cannot repair."""


class LLMClient:
    def __init__(self, config: dict[str, Any], trace_path: str | Path | None = None):
        self.config = config
        self.validation_feedback = ""
        self.trace_path = Path(trace_path) if trace_path else None
        self.task_id: str | None = None
        self.session_id = uuid4().hex[:12]
        self._call_index = 0
        self._generation_id: int | None = None
        self._generation_attempt = 1
        self._phase = "initialization"
        self._path: str | None = None
        self._attempt: int | None = None

    def set_context(
        self,
        *,
        generation_id: int | None,
        generation_attempt: int = 1,
        phase: str,
        path: str | None = None,
        attempt: int | None = None,
    ) -> None:
        self._generation_id = generation_id
        self._generation_attempt = generation_attempt
        self._phase = phase
        self._path = path
        self._attempt = attempt

    def complete(self, role: str, system: str, user: str) -> str:
        if self.validation_feedback:
            user += ("\nOutput validation feedback:\n" + self.validation_feedback
                     + "\nReturn a complete corrected JSON object matching the requested schema. "
                       "Keep the supplied task, evidence and algorithm design unchanged.")
        self._call_index += 1
        started_at = datetime.now(timezone.utc).isoformat()
        api_key = os.environ.get(self.config["api_key_env"], "").strip()
        prompt_hash = hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()
        record: dict[str, Any] = {
            "call_id": f"{self.session_id}-{self._call_index:05d}",
            "call_index": self._call_index,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "generation_id": self._generation_id,
            "generation_attempt": self._generation_attempt,
            "phase": self._phase,
            "path": self._path,
            "attempt": self._attempt,
            "role": role,
            "model": self.config["model"],
            "started_at_utc": started_at,
            "prompt_sha256": prompt_hash,
        }
        started = time.perf_counter()
        try:
            if not api_key:
                raise LLMFatalError(f"Set {self.config['api_key_env']} in the current process environment.")
            payload = {
                "model": self.config["model"],
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0.7,
                "top_p": 1.0,
                "max_tokens": 8192,
                "response_format": {"type": "json_object"},
            }
            # Match the reference's two transport attempts for one logical request.
            # Invalid model output is handled by the calling stage, not this loop.
            record["transport_attempts"] = []
            for transport_attempt in range(1, 3):
                try:
                    response = requests.post(
                        self.config["endpoint"],
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json=payload,
                        timeout=int(self.config.get("timeout_seconds", 600)),
                    )
                    response.raise_for_status()
                except requests.RequestException as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    record["transport_attempts"].append({"attempt": transport_attempt,
                        "status": "failed", "error_type": type(exc).__name__, "http_status": status})
                    if status in {400, 401, 403, 404}:
                        raise LLMFatalError(f"Model request rejected (HTTP {status}); correct configuration before resuming.") from exc
                    if transport_attempt == 2:
                        raise
                    time.sleep(2)
                else:
                    record["transport_attempts"].append({"attempt": transport_attempt, "status": "response_received"})
                    break
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("The model response was truncated at the output limit.")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise LLMError("The model returned an empty response.")
            record.update({
                "status": "response_received",
                "response_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "usage": body.get("usage"),
            })
            return content
        except Exception as exc:
            if isinstance(exc, LLMError) and "response" in str(exc).lower():
                record["status"] = "invalid_response"
            else:
                record["status"] = "failed"
            record["error_type"] = type(exc).__name__
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None:
                record["http_status"] = status
            if isinstance(exc, (LLMError, LLMFatalError)):
                raise
            detail = f"HTTP {status}" if status else type(exc).__name__
            raise LLMError(f"Model request failed ({detail}).") from exc
        finally:
            record["duration_seconds"] = time.perf_counter() - started
            if self.trace_path:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def parse_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise LLMError("The model response is not valid JSON.") from exc
        try:
            result = json.loads(value[start:end + 1])
        except json.JSONDecodeError as nested:
            raise LLMError("The model response is not valid JSON.") from nested
    if not isinstance(result, dict):
        raise LLMError("The model response must be a JSON object.")
    if not _finite_json(result):
        raise LLMError("The model response must not contain NaN or infinity values.")
    return result


def _finite_json(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_json(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite_json(item) for item in value)
    return True
