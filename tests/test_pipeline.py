from __future__ import annotations

from opsonafit import prompts
from opsonafit.llm.router import LLMRouter
from opsonafit.pipeline import Answerer, dense_score
from tests.fakes import PROTEIN_HIT, FakeProvider, FakeRetriever


def answerer(hits=None, provider=None, providers=None):
    if providers is None:
        providers = {"local": provider or FakeProvider()}
    return Answerer(FakeRetriever(hits), LLMRouter(providers), relevance_threshold=0.4)


def test_low_similarity_abstains_without_calling_the_model():
    provider = FakeProvider()
    a = answerer(hits=[{**PROTEIN_HIT, "score": 0.1}], provider=provider)
    result = a.answer("what is the capital of the saxophone nebula?")
    assert result["abstained"] is True
    assert result["answer"] == prompts.ABSTAIN_REPLY
    assert result["sources"] == []
    assert provider.calls == []


def test_keyword_only_hit_cannot_bypass_the_threshold():
    # A BM25-only hit has a large score on another scale; it must count as 0 cosine.
    bm25_only = {**PROTEIN_HIT, "score": 7.3, "score_type": "sparse"}
    assert dense_score(bm25_only) == 0.0
    assert answerer(hits=[bm25_only]).answer("protein?")["abstained"] is True


def test_greeting_skips_retrieval():
    a = answerer()
    result = a.answer("hello")
    assert result["intent"] == "social"
    assert a.retriever.calls == []
    assert result["answer"]


def test_greeting_without_any_model_uses_fixed_reply():
    result = answerer(providers={}).answer("hello")
    assert result["answer"] == prompts.SOCIAL_NO_MODEL


def test_crisis_message_gets_safety_reply_and_no_retrieval():
    a = answerer()
    result = a.answer("I think I took an overdose")
    assert result["answer"] == prompts.CRISIS_REPLIES["self_harm"]
    assert a.retriever.calls == []


def test_allergy_emergency_gets_allergy_reply():
    a = answerer()
    result = a.answer("peanut allergy and my throat is swelling")
    assert result["answer"] == prompts.CRISIS_REPLIES["allergy"]
    assert a.retriever.calls == []


def test_provider_error_becomes_readable_message():
    result = answerer(provider=FakeProvider(error=429)).answer("protein for athletes?")
    assert "rate-limiting" in result["error"]


def test_question_without_model_reports_error_but_keeps_sources():
    result = answerer(providers={}).answer("protein for athletes?")
    assert result["sources"]
    assert "No language model" in result["error"]


def test_prompt_numbers_sources():
    messages = prompts.answer_messages("q", [PROTEIN_HIT])
    assert "[1] Nutrition: Science and Everyday Application" in messages[1]["content"]


def test_empty_model_output_is_an_error_not_a_blank_answer():
    events = list(answerer([PROTEIN_HIT], FakeProvider(pieces=("", "  "))).run("How much protein?"))
    assert events[-1]["type"] == "error"
    assert not any(e["type"] == "done" for e in events)
