"""Small stand-ins for the retriever and a model provider."""

from __future__ import annotations

from opsonafit.llm.base import ModelInfo
from opsonafit.llm.openai_compat import ProviderError

PROTEIN_HIT = {
    "id": "c1",
    "title": "Protein",
    "source_title": "Nutrition: Science and Everyday Application",
    "source_url": "https://example.org/book",
    "license": "CC BY-NC 4.0",
    "text": "Athletes need 1.2 to 2.0 g of protein per kg of body weight per day.",
    "score": 0.82,
}


class FakeRetriever:
    def __init__(self, hits=None):
        self.hits = [PROTEIN_HIT] if hits is None else hits
        self.calls = []
        self.meta = list(self.hits)

    def retrieve(self, query, k=3):
        self.calls.append((query, k))
        return [dict(h) for h in self.hits][:k]


class FakeProvider:
    def __init__(self, pieces=("Protein ", "helps [1]."), free=True, error=None, prefix="local"):
        self.pieces = pieces
        self.free = free
        self.error = error
        self.prefix = prefix
        self.calls = []

    def models(self):
        return [ModelInfo(id=f"{self.prefix}:tiny", label="Tiny", free=self.free)]

    def stream(self, model, messages, *, temperature, max_tokens):
        self.calls.append((model, messages))
        if self.error:
            raise ProviderError(self.prefix, self.error, "boom")
        yield from self.pieces
