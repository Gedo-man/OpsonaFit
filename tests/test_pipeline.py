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


class TopicRetriever(FakeRetriever):
    """Finds the protein passage only when the query mentions protein."""

    def retrieve(self, query, k=3):
        self.calls.append((query, k))
        score = 0.8 if "protein" in query.lower() else 0.1
        return [{**PROTEIN_HIT, "score": score}][:k]


HISTORY = [
    {"role": "user", "content": "How much protein do athletes need?"},
    {"role": "assistant", "content": "About 1.2 to 2.0 g per kg a day [1]."},
]


def test_follow_up_question_is_searched_with_the_previous_question():
    provider = FakeProvider()
    a = Answerer(TopicRetriever(), LLMRouter({"local": provider}), relevance_threshold=0.4)
    result = a.answer("What about for women?", history=HISTORY)
    assert result["abstained"] is False
    queries = [q for q, _ in a.retriever.calls]
    assert queries == [
        "What about for women?",
        "How much protein do athletes need? What about for women?",
    ]
    messages = provider.calls[0][1]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "[1]" not in messages[2]["content"]
    assert messages[-1]["content"].endswith("Question: What about for women?")


def test_follow_up_without_history_still_abstains():
    a = Answerer(TopicRetriever(), LLMRouter({"local": FakeProvider()}), relevance_threshold=0.4)
    assert a.answer("What about for women?")["abstained"] is True


def test_new_topic_in_a_chat_keeps_its_own_search():
    a = answerer()
    a.answer("Is fiber good for runners?", history=HISTORY)
    assert a.retriever.calls[0][0] == "Is fiber good for runners?"


def test_sources_say_how_they_were_found():
    keyword = {**PROTEIN_HIT, "id": "c2", "score": 5.0, "score_type": "sparse"}
    result = answerer(hits=[PROTEIN_HIT, keyword]).answer("protein for athletes?")
    assert [s["match"] for s in result["sources"]] == ["meaning", "keyword"]
