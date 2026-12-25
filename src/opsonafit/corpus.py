"""The knowledge base: textbook chapters in, retrieval passages out.

Each file in `data/raw/` holds one row per chapter or section of an open
textbook (see data/DATASHEET.md). A row may name its own source and license;
rows that do not are from the first book below. Passages are cut from it on the fly by one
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


SOURCE_FIELDS = ("source_title", "source_url", "license", "license_url")
DEFAULT_SOURCE = {
    "source_title": BOOK_TITLE,
    "source_url": BOOK_URL,
    "license": LICENSE,
    "license_url": LICENSE_URL,
}


def load_chapters(*paths: Path) -> list[dict]:
    """Read one or more chapter files; ids must be unique across all of them."""
    chapters = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        chapters += [json.loads(line) for line in text.splitlines() if line]
    ids = [c["id"] for c in chapters]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate chapter ids in {', '.join(map(str, paths))}")
    return chapters


def source_of(chapter: dict) -> dict:
    return {f: chapter.get(f) or DEFAULT_SOURCE[f] for f in SOURCE_FIELDS}


def sources_of(chapters: list[dict]) -> list[dict]:
    """Each distinct source once, in order of first appearance, with its licenses."""
    seen: dict[str, dict] = {}
    for chapter in chapters:
        src = source_of(chapter)
        entry = seen.setdefault(src["source_title"], {**src, "licenses": []})
        if src["license"] not in [lic["license"] for lic in entry["licenses"]]:
            entry["licenses"].append({"license": src["license"], "license_url": src["license_url"]})
    return list(seen.values())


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
                    **source_of(chapter),
                    "source_url": chapter.get("url") or source_of(chapter)["source_url"],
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
