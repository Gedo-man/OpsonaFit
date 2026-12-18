from eval.enterprise_metrics import (
    average_precision,
    gold_context_recall,
    recall_at_k,
    reciprocal_rank,
    summarize,
)


def test_recall_and_rank_metrics_use_gold_ids_only():
    retrieved = ["a", "b", "c"]
    gold = ["b", "c"]
    assert recall_at_k(retrieved, gold) == 1.0
    assert reciprocal_rank(retrieved, gold) == 0.5
    assert gold_context_recall(retrieved, ["b", "missing"]) == 0.5
    assert average_precision(retrieved, gold) == (1 / 2 + 2 / 3) / 2


def test_summarize_averages_each_question():
    report = summarize(
        [
            {"retrieved_ids": ["a"], "gold_ids": ["a"]},
            {"retrieved_ids": ["b"], "gold_ids": ["a"]},
        ]
    )
    assert report["n"] == 2
    assert report["recall_at_k"] == 0.5
    assert report["mrr"] == 0.5
