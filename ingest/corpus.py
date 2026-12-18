"""Canonical corpus loading and provenance normalization.

This module is intentionally independent of embedding and vector-index code.
It establishes exactly which text is eligible for experiments before any model
or retrieval choice can affect the result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
# data/corpus_sources.json lists each source file, its URL, and its license.
# A source is loaded only when included_in_canonical_corpus is true.
CORPUS_REGISTRY_PATH = ROOT / "data" / "corpus_sources.json"

REQUIRED_REGISTRY_FIELDS = {
    "corpus_id",
    "path",
    "included_in_canonical_corpus",
    "source_title",
    "source_url",
    "license",
    "license_url",
    "provenance_status",
}


class CorpusContractError(ValueError):
    """Raised when a corpus or its registry violates the research data contract."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusContractError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise CorpusContractError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def load_registry(path: Path = CORPUS_REGISTRY_PATH) -> list[dict[str, Any]]:
    """Read and validate the corpus registry without loading document text."""
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CorpusContractError(f"Missing corpus registry: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CorpusContractError(f"Invalid corpus registry JSON: {path}") from exc

    if registry.get("schema_version") != 1:
        raise CorpusContractError("Unsupported corpus registry schema version")
    corpora = registry.get("corpora")
    if not isinstance(corpora, list) or not corpora:
        raise CorpusContractError("Corpus registry must contain a non-empty corpora list")

    seen_ids: set[str] = set()
    for source in corpora:
        if not isinstance(source, dict):
            raise CorpusContractError("Every corpus registry entry must be an object")
        missing = REQUIRED_REGISTRY_FIELDS.difference(source)
        if missing:
            raise CorpusContractError(
                f"Corpus registry entry missing required fields: {sorted(missing)}"
            )
        corpus_id = source["corpus_id"]
        if not isinstance(corpus_id, str) or not corpus_id or corpus_id in seen_ids:
            raise CorpusContractError("Corpus IDs must be non-empty and unique")
        seen_ids.add(corpus_id)
        if source["included_in_canonical_corpus"]:
            for field in ("source_title", "source_url", "license", "license_url"):
                if not isinstance(source[field], str) or not source[field].strip():
                    raise CorpusContractError(
                        f"Canonical corpus {corpus_id} is missing {field}"
                    )
            if source["provenance_status"] != "verified":
                raise CorpusContractError(
                    f"Canonical corpus {corpus_id} must have verified provenance"
                )
    return corpora


def load_chunks(root: Path = ROOT, registry_path: Path = CORPUS_REGISTRY_PATH) -> list[dict[str, Any]]:
    """Load chunk dicts from the source files the registry includes.

    Each dict gets corpus_id, source_title, source_url, license, license_url,
    and content_sha256 of its text. Sources marked excluded in the registry
    are skipped.
    """
    chunks: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    for source in load_registry(registry_path):
        if not source["included_in_canonical_corpus"]:
            continue
        source_path = root / source["path"]
        if not source_path.is_file():
            raise CorpusContractError(f"Corpus file does not exist: {source_path}")
        for line_number, row in enumerate(_read_jsonl(source_path), start=1):
            chunk_id = row.get("id")
            text = row.get("text")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise CorpusContractError(f"{source_path}:{line_number}: missing chunk id")
            if chunk_id in seen_chunk_ids:
                raise CorpusContractError(f"Duplicate chunk id: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise CorpusContractError(f"{source_path}:{line_number}: missing chunk text")
            seen_chunk_ids.add(chunk_id)
            normalized = dict(row)
            normalized.update(
                {
                    "corpus_id": source["corpus_id"],
                    "source_title": source["source_title"],
                    "source_url": row.get("source_url") or source["source_url"],
                    "license": source["license"],
                    "license_url": source["license_url"],
                    "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                }
            )
            chunks.append(normalized)
    if not chunks:
        raise CorpusContractError("No chunks were loaded")
    return chunks


def make_checksum(
    chunks: list[dict[str, Any]], embedding_model: str | None = None
) -> dict[str, Any]:
    """Hash the chunk ids and content hashes.

    Startup compares this with data/index/corpus_manifest.json. If they match,
    the saved FAISS index is still valid and chunks are not embedded again.
    The stored key canonical_corpus_sha256 is that hash.
    """
    if not chunks:
        raise CorpusContractError("Cannot checksum zero chunks")
    records = []
    counts: dict[str, int] = {}
    for chunk in chunks:
        corpus_id = str(chunk["corpus_id"])
        counts[corpus_id] = counts.get(corpus_id, 0) + 1
        records.append(
            {
                "id": chunk["id"],
                "corpus_id": corpus_id,
                "content_sha256": chunk["content_sha256"],
            }
        )
    records.sort(key=lambda record: str(record["id"]))
    identity_json = json.dumps(records, sort_keys=True, separators=(",", ":"))
    checksum: dict[str, Any] = {
        "schema_version": 1,
        "chunk_count": len(records),
        "chunk_counts_by_corpus": dict(sorted(counts.items())),
        "canonical_corpus_sha256": hashlib.sha256(identity_json.encode("utf-8")).hexdigest(),
        "chunks": records,
    }
    if embedding_model:
        checksum["embedding_model"] = embedding_model
    return checksum


def save_checksum(checksum: dict[str, Any], path: Path | str) -> None:
    """Write the checksum JSON. Key order is fixed so the file diff stays stable."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(checksum, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def checksum_matches(expected: dict[str, Any], path: Path | str) -> bool:
    """Return whether the checksum file on disk equals expected."""
    try:
        actual = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    fields = ("schema_version", "chunk_count", "canonical_corpus_sha256", "embedding_model")
    return all(actual.get(field) == expected.get(field) for field in fields)
