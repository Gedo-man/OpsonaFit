import json
from pathlib import Path

from opsonafit.corpus import ChunkSpec, build_passages, chunk_text, fingerprint, load_chapters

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


def test_every_eval_answer_is_in_the_corpus():
    chapters = load_chapters(ROOT / "data" / "raw" / "chapters.jsonl")
    text = " ".join(" ".join(c["text"].lower().split()) for c in chapters)
    rows = [
        json.loads(x) for x in (ROOT / "data" / "eval" / "questions.jsonl").read_text().splitlines()
    ]
    assert len(rows) >= 49
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert " ".join(r["answer"].lower().split()) in text, r["id"]
