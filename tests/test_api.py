from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from opsonafit.api.app import Services, create_app
from opsonafit.config import Settings
from opsonafit.llm.router import LLMRouter
from opsonafit.pipeline import Answerer
from tests.fakes import FakeProvider, FakeRetriever


def make_client(retriever=None, provider=None, **settings):
    retriever = retriever or FakeRetriever()
    providers = {"local": provider or FakeProvider()}
    router = LLMRouter(providers)
    services = Services(Answerer(retriever, router), router, chunk_count=1)
    app = create_app(services=services, settings=Settings(**settings))
    client = TestClient(app)
    client.retriever = retriever  # type: ignore[attr-defined]
    return client


def sse_events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_health_reports_chunks_and_models():
    with make_client() as c:
        body = c.get("/health").json()
    assert body == {"status": "ok", "chunks": 1, "models": 1, "default_model": "local:tiny"}


def test_models_lists_free_local_model_as_default():
    with make_client() as c:
        body = c.get("/api/models").json()
    assert body["default"] == "local:tiny"
    assert body["models"][0]["free"] is True


def test_ask_returns_answer_with_numbered_sources():
    with make_client() as c:
        body = c.post("/api/ask", json={"question": "How much protein do athletes need?"}).json()
    assert body["answer"] == "Protein helps [1]."
    assert body["sources"][0]["n"] == 1
    assert body["sources"][0]["license"] == "CC BY-NC 4.0"
    assert body["abstained"] is False


def test_stream_sends_sources_then_tokens_then_done():
    with make_client() as c:
        resp = c.post("/api/ask/stream", json={"question": "protein for athletes?"})
    kinds = [e["type"] for e in sse_events(resp.text)]
    assert kinds == ["meta", "sources", "model", "token", "token", "done"]


def test_rate_limit_returns_429():
    with make_client(rate_limit_max_requests=2) as c:
        codes = [c.post("/api/ask", json={"question": "protein?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


@pytest.mark.parametrize("question", ["", "x" * 1001])
def test_rejects_empty_or_huge_questions(question):
    with make_client() as c:
        assert c.post("/api/ask", json={"question": question}).status_code == 422


def test_ask_accepts_history_and_rejects_too_much():
    turn = {"role": "user", "content": "How much protein do athletes need?"}
    with make_client() as client:
        _check_history(client, turn)


def _check_history(client, turn):
    ok = client.post("/api/ask", json={"question": "and for women?", "history": [turn]})
    assert ok.status_code == 200
    too_many = client.post("/api/ask", json={"question": "and?", "history": [turn] * 41})
    assert too_many.status_code == 422
    bad_role = client.post(
        "/api/ask", json={"question": "and?", "history": [{"role": "system", "content": "x"}]}
    )
    assert bad_role.status_code == 422
