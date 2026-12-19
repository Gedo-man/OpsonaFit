"""Pick a provider and model for each request.

Models are identified as "<provider>:<model>". The local model is free and is
the default when it is configured; hosted providers appear only when their key
is set.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from opsonafit.config import Settings
from opsonafit.llm.base import Messages, ModelInfo, Provider
from opsonafit.llm.openai_compat import OpenAICompatProvider


class NoModelAvailable(RuntimeError):
    pass


def _env_models(var: str, default: dict[str, str]) -> dict[str, str]:
    """Allow `GROQ_MODELS="openai/gpt-oss-20b=GPT-OSS 20B,..."` to override defaults."""
    raw = os.getenv(var)
    if not raw:
        return default
    out: dict[str, str] = {}
    for item in raw.split(","):
        name, _, label = item.strip().partition("=")
        if name:
            out[name] = label or name
    return out


def build_providers(settings: Settings) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    if settings.local_llm_url:
        providers["local"] = OpenAICompatProvider(
            prefix="local",
            base_url=settings.local_llm_url,
            models_offered={settings.local_llm_model: settings.local_llm_label},
            free=True,
            timeout=300.0,  # CPU generation is slow
        )
    if settings.groq_api_key:
        providers["groq"] = OpenAICompatProvider(
            prefix="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
            models_offered=_env_models(
                "GROQ_MODELS",
                {
                    "openai/gpt-oss-120b": "GPT-OSS 120B (Groq)",
                    "openai/gpt-oss-20b": "GPT-OSS 20B (Groq)",
                },
            ),
        )
    if settings.gemini_api_key:
        providers["gemini"] = OpenAICompatProvider(
            prefix="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=settings.gemini_api_key,
            models_offered=_env_models("GEMINI_MODELS", {"gemini-flash-latest": "Gemini Flash"}),
        )
    if settings.hf_token:
        providers["hf"] = OpenAICompatProvider(
            prefix="hf",
            base_url="https://router.huggingface.co/v1",
            api_key=settings.hf_token,
            models_offered=_env_models(
                "HF_MODELS", {"meta-llama/Llama-3.2-3B-Instruct": "Llama 3.2 3B (Hugging Face)"}
            ),
        )
    return providers


class LLMRouter:
    def __init__(self, providers: dict[str, Provider], default_llm_id: str | None = None):
        self.providers = providers
        self.default_llm_id = default_llm_id

    def models(self) -> list[ModelInfo]:
        return [m for p in self.providers.values() for m in p.models()]

    def default(self) -> str | None:
        ids = [m.id for m in self.models()]
        if self.default_llm_id in ids:
            return self.default_llm_id
        free = [m.id for m in self.models() if m.free]
        return (free or ids or [None])[0]

    def resolve(self, llm_id: str | None) -> str:
        ids = {m.id for m in self.models()}
        if llm_id and llm_id in ids:
            return llm_id
        chosen = self.default()
        if chosen is None:
            raise NoModelAvailable("No language model is configured on this server.")
        return chosen

    def stream(
        self,
        llm_id: str | None,
        messages: Messages,
        *,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> Iterator[str]:
        resolved = self.resolve(llm_id)
        prefix, _, model = resolved.partition(":")
        yield from self.providers[prefix].stream(
            model, messages, temperature=temperature, max_tokens=max_tokens
        )

    def complete(self, llm_id: str | None, messages: Messages, **kwargs) -> str:
        return "".join(self.stream(llm_id, messages, **kwargs))
