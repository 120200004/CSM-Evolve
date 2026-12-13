import logging
import sys
import time
from pathlib import Path
from typing import Optional
from .base import BaseClient
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from telemetry import assert_generic_prompt, record_llm

try:
    from openai import OpenAI
except ImportError:
    OpenAI = 'openai'


logger = logging.getLogger(__name__)

class OpenAIClient(BaseClient):

    ClientClass = OpenAI

    def __init__(
        self,
        model: str,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        super().__init__(model, temperature)
        self.top_p = top_p
        self.max_tokens = max_tokens
        
        if isinstance(self.ClientClass, str):
            logger.fatal(f"Package `{self.ClientClass}` is required")
            exit(-1)
        
        self.client = self.ClientClass(api_key=api_key, base_url=base_url)
    
    def _chat_completion_api(self, messages: list[dict], temperature: float, n: int = 1):
        assert_generic_prompt(messages)
        request = dict(model=self.model, messages=messages, temperature=temperature, top_p=self.top_p, n=n,
                       stream=False, extra_body={"enable_thinking": False})
        if self.max_tokens is not None:
            request["max_tokens"] = self.max_tokens
        started = time.time()
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            record_llm("reevo", {**request, "enable_thinking": False}, error=exc, started=started)
            raise
        record_llm("reevo", {**request, "enable_thinking": False}, response=response, started=started)
        return response.choices
