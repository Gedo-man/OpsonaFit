"""The interface every language-model provider implements."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class ModelInfo:
    id: str  # "<provider>:<model>", e.g. "local:qwen" or "groq:openai/gpt-oss-20b"
    label: str  # shown in the model picker
    free: bool  # runs without a paid key


class Provider(Protocol):
    def models(self) -> list[ModelInfo]:
        """Models this provider can serve right now (empty if not configured)."""

    def stream(
        self, model: str, messages: Messages, *, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        """Yield the answer as text pieces as they are generated."""
