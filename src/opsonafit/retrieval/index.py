"""Create the retriever and make sure its saved index matches the corpus.

The index on disk is reused only when its fingerprint (passages + embedding
model) and its rows both match; otherwise it is rebuilt and saved.
"""

from __future__ import annotations

import json
import logging

from opsonafit.config import Settings
from opsonafit.corpus import ChunkSpec, build_passages, fingerprint, load_chapters
from opsonafit.retrieval.dense import Retriever

logger = logging.getLogger("opsonafit.index")


def make_retriever(settings: Settings) -> Retriever:
    if settings.search_backend.lower() == "hybrid":
        from opsonafit.retrieval.hybrid import HybridRetriever

        return HybridRetriever(
            model_name=settings.embedding_model,
            reranker_model=settings.reranker_model or None,
            rerank_top_n=settings.rerank_top_n,
        )
    return Retriever(model_name=settings.embedding_model)


def passages_for(settings: Settings) -> list[dict]:
    spec = ChunkSpec(max_chars=settings.chunk_max_chars, overlap_sentences=settings.chunk_overlap)
    return build_passages(load_chapters(settings.chapters_path), spec)


def load_or_build(settings: Settings) -> Retriever:
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path, meta_path = index_dir / "faiss.index", index_dir / "meta.jsonl"
    manifest_path = index_dir / "manifest.json"

    retriever = make_retriever(settings)
    passages = passages_for(settings)
    expected = fingerprint(passages, settings.embedding_model)

    saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if index_path.exists() and meta_path.exists() and saved.get("fingerprint") == expected:
        retriever.load_index_from_disk(str(index_path), str(meta_path))
        if [m.get("id") for m in retriever.meta] == [p["id"] for p in passages]:
            logger.info("Loaded index from %s (%d passages)", index_dir, len(passages))
            return retriever
        logger.warning("Index rows do not match the corpus; rebuilding")
        retriever = make_retriever(settings)

    retriever.load_document_rows(passages)
    retriever.build_index()
    logger.info("Built index from %d passages", len(passages))
    try:
        retriever.save_index_to_disk(str(index_path), str(meta_path))
        manifest = {"fingerprint": expected, "passages": len(passages)}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    except OSError as exc:
        logger.warning("Could not save index: %s", exc)
    return retriever
