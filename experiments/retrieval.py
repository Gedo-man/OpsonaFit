"""Experiment 1: does search put a passage containing the answer in front of the model?

A passage counts as relevant when it contains the question's reference answer
text, or one of its `alt_answers` (the same fact as worded in another source). Judging relevance by text rather than by passage id keeps the test set
valid under any chunking, so chunking itself can be compared.

Compares three search set-ups (ablation) on the same questions:
  dense            embeddings only (all-MiniLM-L6-v2 + FAISS)
  hybrid           dense + BM25 keywords, fused by reciprocal rank
  hybrid+rerank    hybrid, then a cross-encoder re-orders the top passages (the app default)

    python experiments/retrieval.py            # writes results/retrieval.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opsonafit.config import get_settings  # noqa: E402
from opsonafit.retrieval.dense import Retriever  # noqa: E402
from opsonafit.retrieval.hybrid import HybridRetriever  # noqa: E402
from opsonafit.retrieval.index import passages_for  # noqa: E402

QUESTIONS = ROOT / "data" / "eval" / "questions.jsonl"


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def answers_of(question: dict) -> list[str]:
    return [question["answer"], *question.get("alt_answers", [])]


def first_relevant_rank(hits: list[dict], answers: str | list[str]) -> int | None:
    """1-based rank of the first passage that contains an answer, or None."""
    targets = [norm(a) for a in ([answers] if isinstance(answers, str) else answers)]
    for rank, hit in enumerate(hits, start=1):
        text = norm(hit["text"])
        if any(t in text for t in targets):
            return rank
    return None


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap interval of the mean."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return [round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)]


def evaluate(retriever, questions: list[dict], k: int) -> dict:
    ranks = [
        first_relevant_rank(retriever.retrieve(q["question"], k=k), answers_of(q))
        for q in questions
    ]
    hit = [1.0 if r is not None else 0.0 for r in ranks]
    rr = [1.0 / r if r is not None else 0.0 for r in ranks]
    top1 = [1.0 if r == 1 else 0.0 for r in ranks]
    return {
        "k": k,
        "n": len(questions),
        "recall_at_k": round(sum(hit) / len(hit), 3),
        "recall_at_k_ci95": bootstrap_ci(hit),
        "recall_at_1": round(sum(top1) / len(top1), 3),
        "mrr_at_k": round(sum(rr) / len(rr), 3),
        "misses": [q["id"] for q, r in zip(questions, ranks, strict=True) if r is None],
        "recall_at_k_by_source": {
            src: round(
                sum(
                    r is not None
                    for q, r in zip(questions, ranks, strict=True)
                    if q.get("source") == src
                )
                / sum(q.get("source") == src for q in questions),
                3,
            )
            for src in sorted({q.get("source", "") for q in questions})
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--k", type=int, default=None, help="passages per question (default: app top_k)"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "retrieval.json")
    args = parser.parse_args(argv)

    settings = get_settings()
    k = args.k or settings.top_k
    questions = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line]
    passages = passages_for(settings)
    print(f"{len(questions)} questions, {len(passages)} passages, k={k}")

    setups = {
        "dense": lambda: Retriever(model_name=settings.embedding_model),
        "hybrid": lambda: HybridRetriever(model_name=settings.embedding_model, reranker_model=None),
        "hybrid+rerank": lambda: HybridRetriever(
            model_name=settings.embedding_model,
            reranker_model=settings.reranker_model,
            rerank_top_n=settings.rerank_top_n,
        ),
    }
    results = {}
    for name, make in setups.items():
        retriever = make()
        retriever.load_document_rows(passages)
        retriever.build_index()
        results[name] = evaluate(retriever, questions, k)
        r = results[name]
        print(
            f"{name:14s} Recall@{k} {r['recall_at_k']:.3f} {r['recall_at_k_ci95']}  "
            f"Recall@1 {r['recall_at_1']:.3f}  MRR {r['mrr_at_k']:.3f}"
        )

    report = {
        "main": {**results["hybrid+rerank"], "model": settings.embedding_model},
        "ablation": results,
        "config": {
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "chunk_max_chars": settings.chunk_max_chars,
            "chunk_overlap_sentences": settings.chunk_overlap,
            "passages": len(passages),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
