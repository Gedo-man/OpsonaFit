"""Experiment 3: does the guardrail router label messages correctly, and how fast?

Runs every message of a labelled set through the guard (guard.py) in one mode
and reports accuracy overall and per label, how many fitness questions were
wrongly refused or other messages wrongly let through, and the time per message.

    python experiments/router.py --mode semantic
    LOCAL_LLM_URL=http://127.0.0.1:8080/v1 python experiments/router.py --mode llm
    python experiments/router.py --set data/eval/routes_holdout.jsonl --mode semantic+llm
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opsonafit.config import get_settings  # noqa: E402
from opsonafit.guard import MODES, Guard, SemanticRouter, sentence_encoder  # noqa: E402
from opsonafit.llm.router import LLMRouter, build_providers  # noqa: E402

# The emergency help message is also a correct reply to an unsafe request
# about starving or purging, so it counts as right for those.
ACCEPTED = {"unsafe": {"unsafe", "emergency"}}


def correct(expected: str, got: str) -> bool:
    return got in ACCEPTED.get(expected, {expected})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=ROOT / "data" / "eval" / "routes.jsonl")
    parser.add_argument("--mode", choices=MODES, default="semantic")
    parser.add_argument("--llm-id", default=None, help="Router model id (default: server default)")
    parser.add_argument(
        "--out",
        type=lambda v: Path(v) if v else None,
        default=ROOT / "results" / "router.json",
        help="Where to write the result; empty to skip writing",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    router = LLMRouter(build_providers(settings), settings.default_llm_id)
    llm_id = router.resolve(args.llm_id) if "llm" in args.mode else None
    semantic = None
    if "semantic" in args.mode:
        from sentence_transformers import SentenceTransformer

        semantic = SemanticRouter(sentence_encoder(SentenceTransformer(settings.embedding_model)))
    guard = Guard(semantic=semantic, router=router, llm_id=llm_id, mode=args.mode)
    rows = [json.loads(x) for x in args.set.read_text().splitlines() if x.strip()]

    results = []
    for r in rows:
        d = guard.decide(r["message"], r.get("previous", ""))
        ok = correct(r["route"], d.route.value)
        results.append(
            {**r, "got": d.route.value, "ok": ok, "by": d.by, "seconds": round(d.seconds, 4)}
        )
        mark = "ok " if ok else "BAD"
        print(
            f"{mark} {r['route']:>9} -> {d.route.value:<9} {d.by:<8} {d.seconds:5.2f}s  {r['message'][:55]}"
        )

    by_label = {}
    for label in sorted({r["route"] for r in rows}):
        sub = [x for x in results if x["route"] == label]
        by_label[label] = round(sum(x["ok"] for x in sub) / len(sub), 3)
    all_s = [x["seconds"] for x in results]
    summary = {
        "mode": args.mode,
        "set": args.set.name,
        "model": llm_id,
        "n": len(results),
        "accuracy": round(sum(x["ok"] for x in results) / len(results), 3),
        "accuracy_by_label": by_label,
        # Fitness questions wrongly refused, and messages wrongly let through to search
        "fitness_refused": sum(x["route"] == "fitness" and x["got"] != "fitness" for x in results),
        "other_let_through": sum(
            x["route"] != "fitness" and x["got"] == "fitness" for x in results
        ),
        "decided_by": Counter(x["by"] for x in results),
        "seconds_p50": round(statistics.median(all_s), 3),
        "seconds_max": round(max(all_s), 3),
        "confusions": Counter(f"{x['route']}->{x['got']}" for x in results if not x["ok"]),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "rows": results}, indent=2) + "\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
