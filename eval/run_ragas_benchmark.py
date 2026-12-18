#!/usr/bin/env python3
"""Run RAGAS when the package and an OpenAI-compatible judge key are present.

RAGAS faithfulness, answer relevancy, context precision, and context recall
are LLM-judge metrics. This script refuses to invent those numbers. The
retrieval comparison that runs without a judge is eval/run_enterprise_benchmark.py.

Install when you are ready to spend judge tokens:

    pip install ragas datasets
    export OPENAI_API_KEY=...
    python eval/run_ragas_benchmark.py --samples eval/ragas_samples.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [
                key for key in ("question", "answer", "contexts", "ground_truth") if key not in row
            ]
            if missing:
                raise SystemExit(f"{path}:{line_number}: missing {missing}")
            if not isinstance(row["contexts"], list):
                raise SystemExit(f"{path}:{line_number}: contexts must be a list of strings")
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="RAGAS judge evaluation")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("eval/ragas_report.json"))
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set. RAGAS needs a judge model. "
            "No faithfulness score was computed.",
            file=sys.stderr,
        )
        return 2

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except ImportError:
        print(
            "ragas or datasets is not installed. Run: pip install ragas datasets",
            file=sys.stderr,
        )
        return 2

    samples = _load_jsonl(args.samples)
    dataset = Dataset.from_list(samples)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    payload = {"n": len(samples), "scores": dict(result)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
