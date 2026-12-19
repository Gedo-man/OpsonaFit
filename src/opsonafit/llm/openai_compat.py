"""One client for every provider that speaks the OpenAI chat-completions API.

That covers a local llama.cpp `llama-server` or Ollama, and the hosted Groq,
Hugging Face router and Gemini endpoints, so no vendor SDK is needed.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx

from opsonafit.llm.base import Messages, ModelInfo


@dataclass
class OpenAICompatProvider:
    prefix: str  # id prefix, e.g. "local" or "groq"
    base_url: str  # ends in /v1 (or the provider's equivalent)
    models_offered: dict[str, str]  # model name -> label
    api_key: str | None = None
    free: bool = False
    timeout: float = 120.0
    _client: httpx.Client | None = field(default=None, init=False, repr=False)

    def models(self) -> list[ModelInfo]:
        return [
            ModelInfo(id=f"{self.prefix}:{name}", label=label, free=self.free)
            for name, label in self.models_offered.items()
        ]

    def _http(self) -> httpx.Client:
        if self._client is None:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            self._client = httpx.Client(
                base_url=self.base_url.rstrip("/"),
                headers=headers,
                timeout=httpx.Timeout(self.timeout, connect=10.0),
            )
        return self._client

    def stream(
        self, model: str, messages: Messages, *, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        with self._http().stream("POST", "/chat/completions", json=body) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise ProviderError(self.prefix, resp.status_code, resp.text[:300])
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    yield piece


class ProviderError(RuntimeError):
    def __init__(self, provider: str, status: int, detail: str):
        self.provider = provider
        self.status = status
        super().__init__(f"{provider} returned HTTP {status}: {detail}")

    def user_message(self) -> str:
        if self.status in (401, 403):
            return "The model provider rejected the API key."
        if self.status == 429:
            return "The model provider is rate-limiting requests. Try again in a minute."
        return "The model provider returned an error. Try again or pick another model."
