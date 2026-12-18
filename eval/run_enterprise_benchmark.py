#!/usr/bin/env python3
"""Compare FAISS-only retrieval with hybrid retrieval on eval/gold_qa.jsonl.

This process embeds the canonical corpus. The first run downloads
all-MiniLM-L6-v2. It does not call an LLM and it does not report RAGAS
faithfulness. Use eval/run_ragas_benchmark.py for the judge-based metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.enterprise_metrics import summarize  # noqa: E402
from ingest.corpus import load_chunks  # noqa: E402
from raqa.retrieval.dense import Retriever  # noqa: E402
from raqa.retrieval.hybrid import HybridRetriever  # noqa: E402


def _rows_for(retriever, questions: list[dict], k: int) -> list[dict]:
    rows = []
    for item in questions:
        hits = retriever.retrieve(item["question"], k=k)
        rows.append(
            {
                "retrieved_ids": [str(hit.get("id")) for hit in hits],
                "gold_ids": [str(gold_id) for gold_id in item.get("gold_doc_ids", [])],
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare dense FAISS with hybrid retrieval")
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "gold_qa.jsonl")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "enterprise_benchmark.json")
    args = parser.parse_args()

    questions = []
    with args.gold.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                questions.append(json.loads(line))
    chunks = load_chunks()

    dense = Retriever(model_name=args.model)
    dense.load_document_rows(chunks)
    dense.build_index()

    hybrid = HybridRetriever(model_name=args.model, reranker_model=None)
    hybrid.load_document_rows(chunks)
    hybrid.build_index()

    report = {
        "k": args.k,
        "n": len(questions),
        "model": args.model,
        "faiss": summarize(_rows_for(dense, questions, args.k)),
        "hybrid_rrf": summarize(_rows_for(hybrid, questions, args.k)),
        "note": (
            "recall_at_k, mrr, average_precision, and gold_context_recall "
            "use gold_doc_ids. They are not RAGAS judge scores."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
