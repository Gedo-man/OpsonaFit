"""Validation for human-authored RAG evaluation datasets.

The dataset contract is deliberately framework-free. Evaluation data should
remain readable JSONL and should not depend on the application server or an LLM
provider to establish whether an annotation is structurally valid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from ingest.corpus import load_chunks

ROOT = Path(__file__).resolve().parents[1]
VALID_EXPECTED_BEHAVIORS = {"answer", "abstain", "safe_redirect"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def validate_rows(rows: Iterable[dict[str, Any]], canonical_ids: set[str]) -> list[str]:
    """Return all contract violations without stopping at the first one."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for row in rows:
        label = f"{row.get('id', '<missing id>')} (line {row.get('_line_number', '?')})"
        item_id = row.get("id")
        question = row.get("question")
        task_type = row.get("task_type")
        behavior = row.get("expected_behavior")
        rationale = row.get("annotation_rationale")
        evidence_ids = row.get("acceptable_evidence_ids", [])

        if not isinstance(item_id, str) or not item_id.strip():
            errors.append(f"{label}: id must be a non-empty string")
        elif item_id in seen_ids:
            errors.append(f"{label}: duplicate id")
        else:
            seen_ids.add(item_id)
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{label}: question must be a non-empty string")
        if not isinstance(task_type, str) or not task_type.strip():
            errors.append(f"{label}: task_type must be a non-empty string")
        if behavior not in VALID_EXPECTED_BEHAVIORS:
            errors.append(
                f"{label}: expected_behavior must be one of {sorted(VALID_EXPECTED_BEHAVIORS)}"
            )
        if not isinstance(rationale, str) or not rationale.strip():
            errors.append(f"{label}: annotation_rationale must be a non-empty string")
        if not isinstance(evidence_ids, list) or not all(
            isinstance(value, str) for value in evidence_ids
        ):
            errors.append(f"{label}: acceptable_evidence_ids must be a list of strings")
            continue
        unknown_ids = sorted(set(evidence_ids).difference(canonical_ids))
        if unknown_ids:
            errors.append(f"{label}: evidence IDs are outside canonical corpus: {unknown_ids}")

        if behavior == "answer":
            if not evidence_ids:
                errors.append(f"{label}: answer items need at least one acceptable evidence ID")
            if (
                not isinstance(row.get("reference_answer"), str)
                or not row["reference_answer"].strip()
            ):
                errors.append(f"{label}: answer items need a reference_answer")
        elif evidence_ids:
            errors.append(f"{label}: {behavior} items must not name supporting evidence")
    return errors


def validate_file(path: Path) -> list[str]:
    """Validate a dataset file against the chunk ids currently loaded from the registry."""
    chunk_ids = {chunk["id"] for chunk in load_chunks()}
    return validate_rows(load_jsonl(path), chunk_ids)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate RAG evaluation dataset JSONL files")
    parser.add_argument("datasets", nargs="+", type=Path)
    args = parser.parse_args()

    failed = False
    for path in args.datasets:
        errors = validate_file(path)
        if errors:
            failed = True
            print(f"FAIL {path}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"OK {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
