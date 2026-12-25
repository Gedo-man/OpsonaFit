import json
from pathlib import Path

from opsonafit.corpus import (
    ChunkSpec,
    build_passages,
    chunk_text,
    fingerprint,
    load_chapters,
    sources_of,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = ChunkSpec(max_chars=60, overlap_sentences=1)
TEXT = "Protein builds muscle. Water keeps you cool. Iron carries oxygen. Fat stores energy."


def test_chunks_are_whole_sentences_within_the_limit():
    chunks = chunk_text(TEXT, SPEC)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= SPEC.max_chars
        assert c.endswith(".")


def test_neighbouring_chunks_share_one_sentence():
    a, b = chunk_text(TEXT, SPEC)[:2]
    assert a.split(". ")[-1].rstrip(".") in b


def test_no_overlap_means_disjoint_chunks():
    chunks = chunk_text(TEXT, ChunkSpec(max_chars=60, overlap_sentences=0))
    assert " ".join(chunks) == TEXT


def test_passage_ids_are_stable_and_fingerprint_changes_with_spec():
    chapters = [{"id": "ch", "title": "Ch", "text": TEXT}]
    p1 = build_passages(chapters, SPEC)
    assert [p["id"] for p in p1][:2] == ["ch-000", "ch-001"]
    p2 = build_passages(chapters, ChunkSpec(max_chars=200))
    assert fingerprint(p1, "m") != fingerprint(p2, "m")
    assert fingerprint(p1, "m") != fingerprint(p1, "other-model")


def _corpus_and_questions():
    from opsonafit.config import Settings

    chapters = load_chapters(*Settings().corpus_files)
    rows = [
        json.loads(x) for x in (ROOT / "data" / "eval" / "questions.jsonl").read_text().splitlines()
    ]
    return chapters, rows


def test_every_eval_answer_is_in_the_corpus():
    chapters, rows = _corpus_and_questions()
    text = " ".join(" ".join(c["text"].lower().split()) for c in chapters)
    assert len(rows) >= 96
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        for answer in [r["answer"], *r.get("alt_answers", [])]:
            assert " ".join(answer.lower().split()) in text, r["id"]


def test_every_chapter_has_a_test_question():
    chapters, rows = _corpus_and_questions()
    asked = {r["chapter"] for r in rows}
    names = {c.get("chapter") or c["title"] for c in chapters}
    assert names - asked == set()


def test_rows_keep_their_own_source_and_license():
    chapters = [
        {"id": "a", "title": "A", "text": TEXT},
        {
            "id": "b",
            "title": "B",
            "url": "https://example.org/b",
            "text": TEXT,
            "source_title": "Other Book",
            "source_url": "https://example.org/",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        },
    ]
    passages = build_passages(chapters, SPEC)
    first = next(p for p in passages if p["chapter_id"] == "a")
    other = next(p for p in passages if p["chapter_id"] == "b")
    assert first["license"] == "CC BY-NC 4.0"
    assert other["source_title"] == "Other Book" and other["license"] == "CC BY 4.0"
    assert other["source_url"] == "https://example.org/b"
    assert [s["source_title"] for s in sources_of(chapters)] == [
        "Nutrition: Science and Everyday Application",
        "Other Book",
    ]


def test_shipped_corpus_files_load_together_with_unique_ids():
    from opsonafit.config import Settings

    chapters = load_chapters(*Settings().corpus_files)
    assert len(chapters) > 150
    assert {c.get("license") for c in chapters} >= {"CC BY-NC-SA 4.0", "CC BY 4.0"}
