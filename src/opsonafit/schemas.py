"""Request and response bodies of the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# The browser sends every turn not yet folded into the summary; the server
# keeps the newest that fit its token budget and folds the rest.
MAX_HISTORY_TURNS = 20


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class MemoryIn(BaseModel):
    summary: str = Field(default="", max_length=2000)
    profile: str = Field(default="", max_length=1000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    # Earlier messages of the same chat, oldest first, so follow-up questions
    # such as "what about for women?" can be understood.
    history: list[HistoryTurn] = Field(default_factory=list, max_length=2 * MAX_HISTORY_TURNS)
    memory: MemoryIn = Field(default_factory=lambda: MemoryIn())
    remember: bool = True  # False: the profile is neither used nor updated
    k: int = Field(default=4, ge=1, le=10)
    llm_id: str | None = None


class Source(BaseModel):
    n: int
    id: str
    title: str = ""
    source_title: str = ""
    source_url: str = ""
    license: str = ""
    license_url: str = ""
    text: str = ""
    score: float = 0.0
    match: str = "meaning"  # "meaning" (cosine score) or "keyword" (found only by BM25)


class AskResponse(BaseModel):
    question: str
    answer: str | None
    sources: list[Source] = []
    intent: str | None = None
    model: str | None = None
    abstained: bool = False
    refused: str | None = None  # off_topic, unsafe or injection when the guard declined
    memory: dict | None = None  # updated summary and profile, and how many turns were folded
    error: str | None = None


class ModelOut(BaseModel):
    id: str
    label: str
    free: bool


class ModelsResponse(BaseModel):
    models: list[ModelOut]
    default: str | None
