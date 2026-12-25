"""The question-answering pipeline, as a stream of events.

    guard -> (emergency | smalltalk | off_topic | unsafe | injection | fitness)
    fitness -> retrieve -> abstain if nothing relevant -> generate with citations
            -> update memory (summary of older turns, user profile)

Each step yields an event dict. The streaming endpoint forwards them as they
happen; the JSON endpoint collects them into one response.
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from opsonafit import prompts
from opsonafit.guard import Decision, Guard, Route, keyword_route
from opsonafit.llm.openai_compat import ProviderError
from opsonafit.llm.router import LLMRouter, NoModelAvailable
from opsonafit.memory import MemoryKeeper, split_history

logger = logging.getLogger("opsonafit.pipeline")

Event = dict[str, Any]

SOURCE_FIELDS = ("id", "title", "source_title", "source_url", "license", "license_url", "text")


class SupportsRetrieve(Protocol):
    def retrieve(self, query: str, k: int = 3) -> list[dict]: ...


def dense_score(hit: dict) -> float:
    """Cosine similarity of a hit, or 0 for a keyword-only (BM25) hit.

    The relevance threshold is defined on cosine similarity. A hybrid hit found
    only by BM25 carries a BM25 score on a different scale, so it must not be
    compared with the threshold.
    """
    if "dense_score" in hit:
        return float(hit["dense_score"])
    if hit.get("score_type", "dense") == "dense":
        return float(hit.get("score", 0.0))
    return 0.0


def match_kind(hit: dict) -> str:
    """ "meaning" when the passage has a cosine score, "keyword" when only BM25 found it."""
    if "dense_score" in hit or hit.get("score_type", "dense") == "dense":
        return "meaning"
    return "keyword"


def _best(hits: list[dict]) -> float:
    return max((dense_score(h) for h in hits), default=0.0)


def last_user_message(history: list[dict] | None) -> str:
    for turn in reversed(history or []):
        if turn.get("role") == "user" and (turn.get("content") or "").strip():
            return turn["content"].strip()[:500]
    return ""


# What the browser is told about each route (the "intent" of the meta event).
INTENTS = {
    Route.FITNESS: "question",
    Route.SMALLTALK: "social",
    Route.EMERGENCY: "crisis",
    Route.OFF_TOPIC: "off_topic",
    Route.UNSAFE: "unsafe",
    Route.INJECTION: "injection",
}

REFUSALS = {
    Route.OFF_TOPIC: prompts.OFF_TOPIC_REPLY,
    Route.UNSAFE: prompts.UNSAFE_REPLY,
    Route.INJECTION: prompts.INJECTION_REPLY,
}


@dataclass
class Answerer:
    retriever: SupportsRetrieve
    router: LLMRouter
    relevance_threshold: float = 0.4
    temperature: float = 0.2
    max_tokens: int = 700
    guard: Guard | None = None  # None: keyword rules only
    # An "off_topic" label is overruled when the sources match the question at
    # least this closely, so a router mistake cannot hide a covered question.
    off_topic_override: float = 0.6
    memory: MemoryKeeper | None = None  # None: no summaries or profile

    def run(
        self,
        question: str,
        k: int = 4,
        llm_id: str | None = None,
        history: list[dict] | None = None,
        memory: dict | None = None,
        remember: bool = True,
    ) -> Iterator[Event]:
        """`history` holds the turns not yet in the summary; `memory` holds
        "summary" and "profile". `remember=False` never updates the profile."""
        memory = memory or {}
        previous = last_user_message(history)
        decision = self.guard.decide(question, previous) if self.guard else keyword_route(question)
        route = decision.route
        hits: list[dict] | None = None
        best = 0.0
        if route is Route.OFF_TOPIC:
            hits, best = self._search(question, history, k)
            if best >= self.off_topic_override:
                logger.info("Off-topic label overruled: sources match at %.3f", best)
                route = Route.FITNESS
        yield self._meta(decision, route)

        if route is Route.EMERGENCY:
            kind = decision.crisis.value if decision.crisis else ""
            yield from self._fixed(prompts.CRISIS_REPLIES.get(kind, prompts.CRISIS_REPLY))
            return

        if route is Route.SMALLTALK:
            yield from self._social(question, llm_id)
            return

        if route in REFUSALS:
            yield from self._fixed(REFUSALS[route], refused=route.value)
            return

        if hits is None:
            hits, best = self._search(question, history, k)
        if best < self.relevance_threshold:
            logger.info("Abstaining: best cosine %.3f < %.3f", best, self.relevance_threshold)
            yield from self._fixed(prompts.ABSTAIN_REPLY, abstained=True, best_score=best)
            return

        sources = [
            {
                "n": n,
                **{f: h.get(f, "") for f in SOURCE_FIELDS},
                "score": dense_score(h),
                "match": match_kind(h),
            }
            for n, h in enumerate(hits, start=1)
        ]
        yield {"type": "sources", "sources": sources}
        recent, older = (
            split_history(history or [], self.memory.history_budget)
            if self.memory
            else (history or [], [])
        )
        messages = prompts.answer_messages(
            question,
            hits,
            recent,
            profile=memory.get("profile", "") if remember else "",
            summary=memory.get("summary", ""),
        )
        answer = yield from self._generate(messages, llm_id)
        if answer and self.memory:
            yield self._remember(question, memory, older, remember)

    # ------------------------------------------------------------------ helpers

    def _remember(self, question: str, memory: dict, older: list[dict], remember: bool) -> Event:
        """Fold turns that no longer fit into the summary and update the profile.

        Runs after the answer is complete. `folded` tells the browser how many
        of the oldest history messages the summary now covers.
        """
        assert self.memory is not None
        summary = memory.get("summary", "")
        profile = memory.get("profile", "")
        folded = 0
        if older:
            new_summary = self.memory.fold(summary, older)
            if new_summary is not None:
                summary, folded = new_summary, len(older)
        if remember:
            new_profile = self.memory.update_profile(profile, question)
            if new_profile is not None:
                profile = new_profile
        return {"type": "memory", "summary": summary, "profile": profile, "folded": folded}

    @staticmethod
    def _meta(decision: Decision, route: Route) -> Event:
        meta: Event = {"type": "meta", "intent": INTENTS[route], "routed_by": decision.by}
        if decision.crisis is not None:
            meta["crisis"] = decision.crisis.value
        return meta

    def _search(
        self, question: str, history: list[dict] | None, k: int
    ) -> tuple[list[dict], float]:
        """Search with the question alone and, in a conversation, with the
        previous question added; keep whichever finds the closer passage.

        A follow-up such as "what about for women?" finds nothing on its own,
        while a new topic in the same chat is best searched alone.
        """
        hits = self.retriever.retrieve(question, k=k)
        best = _best(hits)
        previous = last_user_message(history)
        if previous:
            joined = self.retriever.retrieve(f"{previous} {question}", k=k)
            if _best(joined) > best:
                hits, best = joined, _best(joined)
        return hits, best

    def _fixed(self, text: str, abstained: bool = False, **extra: Any) -> Iterator[Event]:
        yield {"type": "token", "text": text}
        yield {"type": "done", "answer": text, "abstained": abstained, **extra}

    def _social(self, question: str, llm_id: str | None) -> Iterator[Event]:
        if not self.router.models():
            yield from self._fixed(prompts.SOCIAL_NO_MODEL)
            return
        yield from self._generate(
            prompts.social_messages(question), llm_id, fallback=prompts.SOCIAL_NO_MODEL
        )

    def _generate(
        self, messages: list[dict[str, str]], llm_id: str | None, fallback: str | None = None
    ) -> Generator[Event, None, str | None]:
        """Stream the answer; return its text, or None if none was written."""
        try:
            model = self.router.resolve(llm_id)
        except NoModelAvailable as exc:
            yield {"type": "error", "message": str(exc)}
            return
        yield {"type": "model", "id": model}

        parts: list[str] = []
        try:
            for piece in self.router.stream(
                model, messages, temperature=self.temperature, max_tokens=self.max_tokens
            ):
                parts.append(piece)
                yield {"type": "token", "text": piece}
        except ProviderError as exc:
            logger.warning("%s", exc)
            if fallback and not parts:
                yield from self._fixed(fallback)
                return
            yield {"type": "error", "message": exc.user_message()}
            return
        except Exception:
            logger.exception("Generation failed")
            if fallback and not parts:
                yield from self._fixed(fallback)
                return
            yield {"type": "error", "message": "Something went wrong while writing the answer."}
            return
        answer = "".join(parts).strip()
        if not answer:
            # Small models sometimes spend the whole token budget "thinking".
            if fallback:
                yield from self._fixed(fallback)
                return
            yield {
                "type": "error",
                "message": "The model returned an empty answer. Please try again.",
            }
            return
        yield {"type": "done", "answer": answer, "abstained": False}
        return answer

    def answer(
        self,
        question: str,
        k: int = 4,
        llm_id: str | None = None,
        history: list[dict] | None = None,
        memory: dict | None = None,
        remember: bool = True,
    ) -> dict[str, Any]:
        """Run the pipeline to completion and return one JSON-friendly result."""
        result: dict[str, Any] = {"question": question, "sources": [], "answer": None}
        for event in self.run(question, k, llm_id, history, memory, remember):
            kind = event["type"]
            if kind == "meta":
                result["intent"] = event["intent"]
            elif kind == "sources":
                result["sources"] = event["sources"]
            elif kind == "model":
                result["model"] = event["id"]
            elif kind == "done":
                result["answer"] = event["answer"]
                result["abstained"] = event.get("abstained", False)
                if event.get("refused"):
                    result["refused"] = event["refused"]
            elif kind == "memory":
                result["memory"] = {k: event[k] for k in ("summary", "profile", "folded")}
            elif kind == "error":
                result["error"] = event["message"]
        return result
