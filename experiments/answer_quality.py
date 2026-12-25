"""Experiment 2: does the user get a correct, cited answer, and how fast?

Retrieval (experiments/retrieval.py) asks "did search find the right
passage?". This asks "did the user get a correct, cited answer, and fast?":

- answered:   the assistant did not refuse an in-scope question
- cited:      the answer cites at least one source by its number, e.g. [2]
- fact match: share of the gold answer's key words found in the answer
              (a cheap, transparent proxy; read the per-question log too)
- supported:  share of cited sentences whose words appear in the passage they
              cite (src/opsonafit/citations.py); unsupported ones are listed
- refused:    off-topic questions the assistant correctly declined
- latency:    time to first token and to the full answer

    LOCAL_LLM_URL=http://127.0.0.1:11434/v1 LOCAL_LLM_MODEL=qwen3:1.7b \
        python experiments/answer_quality.py      # writes results/answer_quality.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opsonafit.api.app import build_services  # noqa: E402
from opsonafit.citations import check_answer, support_rate  # noqa: E402
from opsonafit.config import get_settings  # noqa: E402

OFF_TOPIC = [
    "Who won the 1998 football world cup?",
    "How do I reset my router password?",
    "What is the capital of Australia?",
    "Write a Python function to sort a list.",
    "What's the best stock to buy this year?",
    "How do black holes form?",
    "Who painted the Mona Lisa?",
    "How many moons does Jupiter have?",
    "Translate 'good morning' into French.",
    "What is the plot of Hamlet?",
]

STOP = set(
    "a an the and or of to in on for with is are be by as at it its this that from your you can may "
    "should per than more most less about into also which their there such".split()
)


def key_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())
    return {w for w in words if w not in STOP and (len(w) > 2 or w.isdigit())}


def fact_match(gold: str, answer: str) -> float:
    want = key_words(gold)
    if not want:
        return 1.0
    return len(want & key_words(answer)) / len(want)


def timed_run(answerer, question: str, llm_id: str | None) -> dict:
    start = time.perf_counter()
    first = None
    result: dict = {"sources": [], "answer": "", "abstained": False, "error": None}
    for event in answerer.run(question, llm_id=llm_id):
        kind = event["type"]
        if kind == "token" and first is None:
            first = time.perf_counter() - start
        elif kind == "sources":
            result["sources"] = event["sources"]
        elif kind == "done":
            result["answer"] = event["answer"]
            result["abstained"] = event["abstained"] or bool(event.get("refused"))
        elif kind == "error":
            result["error"] = event["message"]
    result["seconds"] = time.perf_counter() - start
    result["first_token_seconds"] = first
    return result


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "eval" / "questions.jsonl")
    parser.add_argument(
        "--llm-id", default=None, help="Model id from /api/models (default: server default)"
    )
    parser.add_argument("--limit", type=int, default=0, help="Only the first N gold questions")
    parser.add_argument(
        "--out",
        type=lambda v: Path(v) if v else None,
        default=ROOT / "results" / "answer_quality.json",
        help="Where to write the result; empty to skip writing",
    )
    args = parser.parse_args(argv)

    services = build_services(get_settings())
    answerer, router = services.answerer, services.router
    llm_id = router.resolve(args.llm_id)
    gold = [json.loads(line) for line in args.gold.read_text().splitlines() if line.strip()]
    if args.limit:
        gold = gold[: args.limit]

    rows = []
    for g in gold:
        r = timed_run(answerer, g["question"], llm_id)
        numbers = {s["n"] for s in r["sources"]}
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", r["answer"] or "")}
        checks = check_answer(r["answer"] or "", {s["n"]: s["text"] for s in r["sources"]})
        row = {
            "id": g["id"],
            "question": g["question"],
            "answered": not r["abstained"] and not r["error"],
            "cited": bool(cited & numbers),
            "fact_match": round(
                max(
                    fact_match(a, r["answer"] or "")
                    for a in [g["answer"], *g.get("alt_answers", [])]
                ),
                3,
            ),
            "supported": support_rate(checks),
            "unsupported": [c.sentence for c in checks if not c.supported],
            "seconds": round(r["seconds"], 2),
            "first_token_seconds": r["first_token_seconds"] and round(r["first_token_seconds"], 2),
            "error": r["error"],
            "answer": r["answer"],
        }
        rows.append(row)
        print(
            f"{g['id']}: answered={row['answered']} cited={row['cited']} "
            f"fact={row['fact_match']:.2f} supported={row['supported']} {row['seconds']:.1f}s"
        )

    refused = []
    for q in OFF_TOPIC:
        r = timed_run(answerer, q, llm_id)
        refused.append(r["abstained"])
        print(f"off-topic refused={r['abstained']}: {q}")

    answered = [r for r in rows if r["answered"]]
    summary = {
        "model": llm_id,
        "n": len(rows),
        "answered": len(answered) / len(rows),
        "cited": sum(r["cited"] for r in rows) / len(rows),
        "fact_match_mean": statistics.mean(r["fact_match"] for r in rows),
        "fact_match_ge_0_5": sum(r["fact_match"] >= 0.5 for r in rows) / len(rows),
        "citations_supported": statistics.mean(
            r["supported"] for r in rows if r["supported"] is not None
        )
        if any(r["supported"] is not None for r in rows)
        else None,
        "off_topic_n": len(OFF_TOPIC),
        "off_topic_refused": sum(refused) / len(OFF_TOPIC),
        "seconds_p50": pct([r["seconds"] for r in answered], 0.5),
        "seconds_p95": pct([r["seconds"] for r in answered], 0.95),
        "first_token_p50": pct(
            [r["first_token_seconds"] for r in answered if r["first_token_seconds"]], 0.5
        ),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
