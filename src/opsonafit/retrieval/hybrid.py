from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

from opsonafit.retrieval.chunk_hash import content_sha256
from opsonafit.retrieval.dense import Retriever
from opsonafit.telemetry import get_tracer

logger = logging.getLogger("opsonafit.hybrid_retriever")


def build_cross_encoder(model_name: str):
    """Load a sentence-transformers cross-encoder. Tests patch this function."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


class HybridRetriever(Retriever):
    """Dense FAISS retrieval, BM25, reciprocal rank fusion, optional reranking.

    There is one vector index: the FAISS file built by ``python -m ingest.build_index``.
    Metadata for vector row ``i`` lives in the matching line of ``meta.jsonl``.
    ``score`` on each hit stays the dense cosine when the hit came from FAISS,
    so ``RELEVANCE_THRESHOLD`` still compares inner products of normalized
    embeddings. ``fusion_score`` and ``rerank_score`` are separate.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        reranker_model: str | None = None,
        rrf_k: int = 60,
        dense_fetch_k: int = 8,
        sparse_fetch_k: int = 8,
        rerank_top_n: int = 5,
    ):
        super().__init__(model_name=model_name)
        self.reranker_model = reranker_model
        self.rrf_k = rrf_k
        self.dense_fetch_k = dense_fetch_k
        self.sparse_fetch_k = sparse_fetch_k
        self.rerank_top_n = rerank_top_n
        self._tokenized_rows: list[list[str]] = []
        self._row_lookup: list[dict] = []
        self._doc_freq: dict[str, int] = {}
        self._avg_doc_len = 0.0
        self._reranker = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    def _source_rows(self) -> list[dict]:
        if self.docs:
            return list(self.docs)
        if self.meta:
            return list(self.meta)
        return []

    def _rebuild_sparse_index(self) -> None:
        rows = self._source_rows()
        tokenized_rows: list[list[str]] = []
        row_lookup: list[dict] = []
        doc_freq: dict[str, int] = defaultdict(int)

        for row in rows:
            text = str(row.get("text", ""))
            tokens = self._tokenize(text)
            if not tokens:
                continue
            tokenized_rows.append(tokens)
            row_lookup.append(dict(row))
            for token in set(tokens):
                doc_freq[token] += 1

        self._tokenized_rows = tokenized_rows
        self._row_lookup = row_lookup
        self._doc_freq = dict(doc_freq)
        self._avg_doc_len = (
            sum(len(tokens) for tokens in tokenized_rows) / len(tokenized_rows)
            if tokenized_rows
            else 0.0
        )

    def _bm25_score(self, query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> float:
        if not query_tokens or not doc_tokens or self._avg_doc_len <= 0:
            return 0.0

        doc_counts = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        k1 = 1.5
        b = 0.75
        score = 0.0
        unique_query_tokens = set(query_tokens)
        total_docs = max(len(self._tokenized_rows), 1)

        for token in unique_query_tokens:
            tf = doc_counts.get(token, 0)
            if tf <= 0:
                continue
            df = self._doc_freq.get(token, 0)
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * doc_len / self._avg_doc_len)
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    def _bm25_retrieve(self, query: str, k: int) -> list[dict]:
        if not self._tokenized_rows:
            return []
        query_tokens = self._tokenize(query)
        scored: list[tuple[float, int]] = []
        for idx, doc_tokens in enumerate(self._tokenized_rows):
            scored.append((self._bm25_score(query_tokens, doc_tokens), idx))
        scored.sort(key=lambda item: item[0], reverse=True)

        hits: list[dict] = []
        for score, idx in scored[:k]:
            row = dict(self._row_lookup[idx])
            row["sparse_score"] = float(score)
            hits.append(row)
        return hits

    def _load_reranker(self):
        if self._reranker is not None or not self.reranker_model:
            return self._reranker
        try:
            self._reranker = build_cross_encoder(self.reranker_model)
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Reranker disabled (%s): %s", self.reranker_model, exc)
            self._reranker = None
        return self._reranker

    def _known_content_hashes(self) -> set[str]:
        hashes: set[str] = set()
        for row in list(self.meta) + list(self.docs):
            text = str(row.get("text") or "")
            if not text.strip():
                continue
            stored = str(row.get("content_sha256") or "")
            hashes.add(stored or content_sha256(text))
        return hashes

    def load_documents(self, path: str):
        super().load_documents(path)
        self._rebuild_sparse_index()

    def load_document_rows(self, rows: List[Dict]):
        super().load_document_rows(rows)
        self._rebuild_sparse_index()

    def load_documents_many(self, paths: List[str]):
        super().load_documents_many(paths)
        self._rebuild_sparse_index()

    def load_index_from_disk(self, index_path: str, meta_path: str):
        super().load_index_from_disk(index_path, meta_path)
        self._rebuild_sparse_index()

    def build_index(self):
        super().build_index()
        self._rebuild_sparse_index()

    def append_chunks(self, chunks: List[Dict]) -> int:
        """Append chunks whose text is not already in the index.

        A new id with the same text is a no-op. Canonical builds still keep
        one row per chunk id; this guard is for dynamic ingest.
        """
        known = self._known_content_hashes()
        fresh: list[dict] = []
        for chunk in chunks:
            text = str(chunk.get("text") or "")
            if not text.strip():
                continue
            digest = str(chunk.get("content_sha256") or "") or content_sha256(text)
            if digest in known:
                continue
            row = dict(chunk)
            row["content_sha256"] = digest
            fresh.append(row)
            known.add(digest)
        added = super().append_chunks(fresh)
        if added:
            self._rebuild_sparse_index()
        return added

    def _dense_retrieve(self, query: str, k: int) -> list[dict]:
        return super().retrieve(query, k)

    def retrieve(self, query: str, k: int = 3) -> List[Dict]:
        if self.index is None:
            raise RuntimeError("Index not built or loaded")

        tracer = get_tracer()
        with tracer.start_as_current_span("retrieval.hybrid") as span:
            with tracer.start_as_current_span("retrieval.dense"):
                dense_hits = self._dense_retrieve(query, k=max(k, self.dense_fetch_k))
            with tracer.start_as_current_span("retrieval.sparse"):
                sparse_hits = self._bm25_retrieve(query, k=max(k, self.sparse_fetch_k))

            candidates: dict[str, dict] = {}
            with tracer.start_as_current_span("retrieval.fusion"):
                for rank, hit in enumerate(dense_hits, start=1):
                    hit_copy = dict(hit)
                    hit_id = str(hit_copy.get("id", f"dense-{rank}"))
                    hit_copy["dense_score"] = float(
                        hit_copy.get("dense_score", hit_copy.get("score", 0.0))
                    )
                    hit_copy["dense_rank"] = rank
                    hit_copy["fusion_score"] = 1.0 / (self.rrf_k + rank)
                    candidates[hit_id] = hit_copy

                for rank, hit in enumerate(sparse_hits, start=1):
                    hit_copy = dict(hit)
                    hit_id = str(hit_copy.get("id", f"sparse-{rank}"))
                    existing = candidates.get(hit_id)
                    hit_copy["sparse_rank"] = rank
                    if existing is None:
                        hit_copy["fusion_score"] = 1.0 / (self.rrf_k + rank)
                        candidates[hit_id] = hit_copy
                    else:
                        existing["sparse_score"] = float(hit_copy.get("sparse_score", 0.0))
                        existing["sparse_rank"] = rank
                        existing["fusion_score"] = float(existing.get("fusion_score", 0.0)) + (
                            1.0 / (self.rrf_k + rank)
                        )

                ranked = sorted(
                    candidates.values(),
                    key=lambda item: (
                        float(item.get("fusion_score", 0.0)),
                        float(item.get("dense_score", 0.0)),
                    ),
                    reverse=True,
                )

            reranker = self._load_reranker()
            if reranker is not None and ranked:
                with tracer.start_as_current_span("retrieval.rerank"):
                    shortlist = ranked[: max(k, self.rerank_top_n)]
                    pairs = [(query, str(row.get("text", ""))) for row in shortlist]
                    try:
                        rerank_scores = reranker.predict(pairs)
                        for row, score in zip(shortlist, rerank_scores, strict=True):
                            row["rerank_score"] = float(score)
                        shortlist.sort(
                            key=lambda item: (
                                float(item.get("rerank_score", float("-inf"))),
                                float(item.get("fusion_score", 0.0)),
                            ),
                            reverse=True,
                        )
                        ranked = shortlist + ranked[len(shortlist) :]
                    except Exception as exc:  # pragma: no cover - defensive fallback
                        logger.warning("Reranking failed for query %r: %s", query, exc)

            final = []
            for row in ranked[:k]:
                row = dict(row)
                if "dense_score" in row:
                    row["score"] = float(row["dense_score"])
                    row["score_type"] = "dense"
                else:
                    row["score"] = float(row.get("sparse_score", 0.0))
                    row["score_type"] = "sparse"
                final.append(row)
            span.set_attribute("retrieval.hit_count", len(final))
            return final
