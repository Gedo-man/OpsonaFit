"""The knowledge base: textbook chapters in, retrieval passages out.

`data/raw/chapters.jsonl` holds one row per chapter of the open textbook
(see data/DATASHEET.md). Passages are cut from it on the fly by one
deterministic chunker, so the corpus, its chunking and its fingerprint are
fully reproducible from that single file and two numbers.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

BOOK_TITLE = "Nutrition: Science and Everyday Application"
BOOK_URL = "https://openwa.pressbooks.pub/nutritionscience2e0630/"
LICENSE = "CC BY-NC 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"

# Split after ., ! or ? followed by whitespace and an upper-case letter or digit.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")


@dataclass(frozen=True)
class ChunkSpec:
    """How chapters are cut into passages."""

    max_chars: int = 900  # target passage length
    overlap_sentences: int = 1  # sentences repeated at the start of the next passage


def load_chapters(path: Path) -> list[dict]:
    chapters = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    ids = [c["id"] for c in chapters]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate chapter ids in {path}")
    return chapters


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(" ".join(text.split())) if s]


def chunk_text(text: str, spec: ChunkSpec) -> list[str]:
    """Greedily pack whole sentences into passages of at most `max_chars`.

    A sentence longer than `max_chars` becomes its own passage. Consecutive
    passages share `overlap_sentences` sentences so a fact that straddles a
    boundary is still found whole.
    """
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence])) > spec.max_chars:
            chunks.append(" ".join(current))
            current = current[-spec.overlap_sentences :] if spec.overlap_sentences else []
            # Drop the overlap if it alone would overflow with the new sentence.
            if current and len(" ".join([*current, sentence])) > spec.max_chars:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_passages(chapters: list[dict], spec: ChunkSpec) -> list[dict]:
    passages = []
    for chapter in chapters:
        for i, text in enumerate(chunk_text(chapter["text"], spec)):
            passages.append(
                {
                    "id": f"{chapter['id']}-{i:03d}",
                    "chapter_id": chapter["id"],
                    "title": chapter["title"],
                    "text": text,
                    "source_title": BOOK_TITLE,
                    "source_url": chapter.get("url") or BOOK_URL,
                    "license": LICENSE,
                    "license_url": LICENSE_URL,
                }
            )
    return passages


def fingerprint(passages: list[dict], embedding_model: str) -> str:
    """Changes whenever the passages or the embedding model change."""
    h = hashlib.sha256(embedding_model.encode())
    for p in passages:
        h.update(p["id"].encode())
        h.update(b"\0")
        h.update(p["text"].encode())
        h.update(b"\0")
    return h.hexdigest()
