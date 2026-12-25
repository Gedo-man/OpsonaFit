"""Runtime settings, read once from environment variables (and `.env` if present)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"

    # Retrieval
    embedding_model: str = "all-MiniLM-L6-v2"
    search_backend: str = "hybrid"  # "hybrid" or "dense"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 5
    top_k: int = 4
    relevance_threshold: float = 0.4  # minimum dense cosine of the best passage
    index_dir: Path = ROOT / "data" / "index"
    # Knowledge base files, one row per chapter or section (see data/DATASHEET.md)
    corpus_files: list[Path] = [
        ROOT / "data" / "raw" / "chapters.jsonl",
        ROOT / "data" / "raw" / "human_nutrition.jsonl",
    ]
    chunk_max_chars: int = 900
    chunk_overlap: int = 1  # sentences shared by neighbouring passages

    # Local small language model: any OpenAI-compatible server (llama.cpp's
    # llama-server, Ollama). Free and CPU-only; the default answer engine.
    local_llm_url: str | None = None  # e.g. http://127.0.0.1:8080/v1
    local_llm_model: str = "local"
    local_llm_label: str = "Local model (free, CPU)"

    # Hosted providers, used only when a key is set
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    hf_token: str | None = None
    default_llm_id: str | None = None

    # Guardrails (src/opsonafit/guard.py): "semantic" (embeddings, the default),
    # "semantic+llm" (ask the chat model when the semantic scores are close),
    # "llm" (the chat model decides) or "keywords" (fixed rules only)
    guard_mode: str = "semantic"
    router_llm_id: str | None = None  # model for the llm modes; empty means the default
    off_topic_override: float = 0.6  # sources this close overrule an "off_topic" label

    # Memory (src/opsonafit/memory.py): recent turns up to a token budget, a
    # running summary of older turns, and a profile of facts the user states
    memory_enabled: bool = True
    history_token_budget: int = 1200
    memory_llm_id: str | None = None  # model for summaries; empty means the default

    # Abuse protection
    rate_limit_max_requests: int = 30
    rate_limit_window_seconds: int = 60
    # Proxies in front of the app that append to X-Forwarded-For (1 on the
    # Hugging Face Space). 0 ignores the header and uses the connecting address.
    forwarded_hops: int = 1
    sse_keepalive_seconds: float = 10.0

    # Generation
    max_answer_tokens: int = 700
    answer_temperature: float = 0.2


@lru_cache
def get_settings() -> Settings:
    return Settings()
