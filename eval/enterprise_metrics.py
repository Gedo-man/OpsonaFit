"""Retrieval metrics that can be computed from gold document ids.

These are the numbers a systems comparison can report without an LLM judge.
RAGAS context precision and context recall are related, but the published
RAGAS versions ask a model whether a passage was useful. Do not label the
functions here as RAGAS scores.
"""

from __future__ import annotations

from typing import Sequence


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    if not gold_ids:
        return 0.0
    found = set(retrieved_ids)
    return 1.0 if any(gold_id in found for gold_id in gold_ids) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    gold = set(gold_ids)
    for index, retrieved_id in enumerate(retrieved_ids, start=1):
        if retrieved_id in gold:
            return 1.0 / index
    return 0.0


def average_precision(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    hits = 0
    total = 0.0
    for index, retrieved_id in enumerate(retrieved_ids, start=1):
        if retrieved_id in gold:
            hits += 1
            total += hits / index
    return total / len(gold)


def gold_context_recall(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    """Fraction of gold ids that appear anywhere in the retrieved list."""
    gold = [gold_id for gold_id in gold_ids if gold_id]
    if not gold:
        return 0.0
    found = set(retrieved_ids)
    return len([gold_id for gold_id in gold if gold_id in found]) / len(gold)


def summarize(rows: Sequence[dict]) -> dict[str, float]:
    """Mean of recall_at_k, mrr, average_precision, and gold_context_recall."""
    count = len(rows)
    if count == 0:
        return {
            "n": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "average_precision": 0.0,
            "gold_context_recall": 0.0,
        }
    recall = mrr = ap = crec = 0.0
    for row in rows:
        retrieved = row["retrieved_ids"]
        gold = row["gold_ids"]
        recall += recall_at_k(retrieved, gold)
        mrr += reciprocal_rank(retrieved, gold)
        ap += average_precision(retrieved, gold)
        crec += gold_context_recall(retrieved, gold)
    return {
        "n": float(count),
        "recall_at_k": recall / count,
        "mrr": mrr / count,
        "average_precision": ap / count,
        "gold_context_recall": crec / count,
    }
