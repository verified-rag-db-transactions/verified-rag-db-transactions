"""Client for the self-hosted LLM (OpenAI-compatible vLLM server in serving/)."""
import time
from dataclasses import dataclass

import requests
from openai import OpenAI

import config


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class LLM:
    def __init__(self, base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY,
                 model=config.LLM_MODEL, timeout=config.LLM_TIMEOUT_S):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = OpenAI(base_url=self.base_url, api_key=api_key or "EMPTY",
                             timeout=timeout, max_retries=0)

    def chat(self, messages, max_tokens=512, temperature=0.0) -> LLMResult:
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature)
        latency = time.perf_counter() - t0
        usage = r.usage
        return LLMResult(
            text=(r.choices[0].message.content or "").strip(),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
        )

    def health(self, timeout=5.0) -> bool:
        """True if the server is up and warm. A scaled-to-zero server is started by this call."""
        try:
            return requests.get(self.base_url.removesuffix("/v1") + "/health", timeout=timeout).ok
        except requests.RequestException:
            return False
