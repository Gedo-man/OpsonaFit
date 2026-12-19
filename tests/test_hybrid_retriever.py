from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def _fake_embeddings(texts, convert_to_numpy=True, normalize_embeddings=True):
    import numpy as np

    if isinstance(texts, str):
        texts = [texts]
    rows = []
    for text in texts:
        lower = (text or "").lower()
        vector = np.zeros(4, dtype=np.float32)
        if "protein" in lower:
            vector[0] = 1.0
        if "hydrat" in lower:
            vector[1] = 1.0
        if "creatine" in lower:
            vector[2] = 1.0
        if not vector.any():
            vector[3] = 1.0
        if normalize_embeddings:
            norm = float(np.linalg.norm(vector))
            if norm:
                vector = vector / norm
        rows.append(vector)
    return np.stack(rows)


def _corpus(tmp_path: Path) -> Path:
    path = tmp_path / "docs.jsonl"
    path.write_text(
        "\n".join(
            [
                '{"id":"d1","title":"Protein timing","text":"Protein after training helps recovery."}',
                '{"id":"d2","title":"Hydration","text":"Hydration matters for endurance athletes."}',
                '{"id":"d3","title":"Creatine","text":"Creatine supports repeated sprint performance."}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_hybrid_fusion_ranks_protein_first_without_reranker(tmp_path: Path):
    mock_st = MagicMock()
    mock_st.encode.side_effect = _fake_embeddings
    with patch("opsonafit.retrieval.dense.SentenceTransformer", return_value=mock_st):
        from opsonafit.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever(model_name="mock", reranker_model=None)
        retriever.load_documents(str(_corpus(tmp_path)))
        retriever.build_index()
        hits = retriever.retrieve("How much protein after training?", k=2)

    assert hits[0]["id"] == "d1"
    assert hits[0]["score_type"] == "dense"
    assert "fusion_score" in hits[0]
    assert hits[0]["score"] == hits[0]["dense_score"]


def test_reranker_can_override_fusion_order(tmp_path: Path):
    mock_st = MagicMock()
    mock_st.encode.side_effect = _fake_embeddings
    mock_encoder = MagicMock()
    mock_encoder.predict.return_value = [0.1, 0.9, 0.2]
    with (
        patch("opsonafit.retrieval.dense.SentenceTransformer", return_value=mock_st),
        patch("opsonafit.retrieval.hybrid.build_cross_encoder", return_value=mock_encoder),
    ):
        from opsonafit.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever(model_name="mock", reranker_model="mock-reranker")
        retriever.load_documents(str(_corpus(tmp_path)))
        retriever.build_index()
        hits = retriever.retrieve("How much protein after training?", k=2)

    assert hits[0]["rerank_score"] == 0.9
    assert hits[0]["id"] != "d1"
    assert hits[0]["score_type"] == "dense"


def test_append_chunks_skips_duplicate_content(tmp_path: Path):
    corpus = tmp_path / "docs.jsonl"
    corpus.write_text(
        '{"id":"d1","title":"Protein timing","text":"Protein after training helps recovery."}\n',
        encoding="utf-8",
    )
    mock_st = MagicMock()
    mock_st.encode.side_effect = _fake_embeddings
    with patch("opsonafit.retrieval.dense.SentenceTransformer", return_value=mock_st):
        from opsonafit.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever(model_name="mock")
        retriever.load_documents(str(corpus))
        retriever.build_index()
        added = retriever.append_chunks(
            [
                {
                    "id": "d2",
                    "title": "Protein timing duplicate",
                    "text": "Protein after training helps recovery.",
                }
            ]
        )

    assert added == 0


def test_retrieve_records_opentelemetry_spans(tmp_path: Path):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    mock_st = MagicMock()
    mock_st.encode.side_effect = _fake_embeddings
    with patch("opsonafit.retrieval.dense.SentenceTransformer", return_value=mock_st):
        from opsonafit.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever(model_name="mock", reranker_model=None)
        retriever.load_documents(str(_corpus(tmp_path)))
        retriever.build_index()
        retriever.retrieve("protein after training", k=1)

    names = {span.name for span in exporter.get_finished_spans()}
    assert {"retrieval.hybrid", "retrieval.dense", "retrieval.sparse", "retrieval.fusion"} <= names
