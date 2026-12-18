"""Create the retriever and make sure its index matches the current corpus.

On startup: optionally pull a prebuilt index from the Hugging Face Hub, then
load it from disk if its checksum matches the corpus and embedding model, and
otherwise rebuild it from the canonical chunks and save it.
"""

from __future__ import annotations

import logging

from ingest.corpus import checksum_matches, load_chunks, make_checksum, save_checksum
from raqa import hub_store
from raqa.config import Settings
from raqa.retrieval.dense import Retriever

logger = logging.getLogger("raqa.index")


def make_retriever(settings: Settings) -> Retriever:
    if settings.search_backend.lower() == "hybrid":
        from raqa.retrieval.hybrid import HybridRetriever

        return HybridRetriever(
            model_name=settings.embedding_model,
            reranker_model=settings.reranker_model or None,
            rerank_top_n=settings.rerank_top_n,
        )
    return Retriever(model_name=settings.embedding_model)


def load_or_build(settings: Settings) -> Retriever:
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "faiss.index"
    meta_path = index_dir / "meta.jsonl"
    checksum_path = index_dir / "corpus_manifest.json"

    if settings.index_hf_repo_id and settings.hf_token:
        if hub_store.try_download_index(
            settings.index_hf_repo_id, settings.index_hf_path, str(index_dir), settings.hf_token
        ):
            logger.info("Pulled index from Hub repo %s", settings.index_hf_repo_id)

    retriever = make_retriever(settings)
    chunks = load_chunks()
    expected = make_checksum(chunks, embedding_model=settings.embedding_model)

    if index_path.exists() and meta_path.exists() and checksum_matches(expected, checksum_path):
        retriever.load_index_from_disk(str(index_path), str(meta_path))
        # The manifest describes the corpus, not the files next to it: a copied
        # or half-written index can sit beside a valid manifest. Check the rows.
        if [m.get("id") for m in retriever.meta] == [c["id"] for c in chunks]:
            logger.info("Loaded index from %s (%d chunks)", index_dir, len(chunks))
            return retriever
        logger.warning("Index rows do not match the corpus; rebuilding")
    elif index_path.exists() or meta_path.exists():
        logger.warning("Index on disk is stale for this corpus; rebuilding")
    retriever.load_document_rows(chunks)
    retriever.build_index()
    logger.info("Built index from %d chunks", len(chunks))
    try:
        retriever.save_index_to_disk(str(index_path), str(meta_path))
        save_checksum(expected, checksum_path)
    except OSError as exc:
        logger.warning("Could not save index: %s", exc)
    return retriever
