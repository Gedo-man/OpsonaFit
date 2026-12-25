"""FastAPI application: JSON and streaming endpoints plus the built web UI.

`create_app()` takes an optional `Services` object. Production builds the real
retriever and model router at startup; tests pass fakes, so no model or index
is loaded and nothing needs patching.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from opsonafit.api.ratelimit import SlidingWindowLimiter, client_key
from opsonafit.api.sse import stream_events
from opsonafit.config import ROOT, Settings, get_settings
from opsonafit.guard import MODES, Guard, SemanticRouter, sentence_encoder
from opsonafit.llm.router import LLMRouter
from opsonafit.memory import MemoryKeeper
from opsonafit.pipeline import Answerer
from opsonafit.schemas import AskRequest, AskResponse, ModelOut, ModelsResponse

logger = logging.getLogger("opsonafit.api")

FRONTEND_DIST = ROOT / "frontend" / "dist"


@dataclass
class Services:
    answerer: Answerer
    router: LLMRouter
    chunk_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def build_services(settings: Settings) -> Services:
    from opsonafit.llm.router import build_providers
    from opsonafit.retrieval.index import load_or_build
    from opsonafit.telemetry import configure_telemetry

    configure_telemetry()
    retriever = load_or_build(settings)
    router = LLMRouter(build_providers(settings), settings.default_llm_id)
    if not router.models():
        logger.warning("No language model configured: set LOCAL_LLM_URL or a provider key")
    answerer = Answerer(
        retriever=retriever,
        router=router,
        relevance_threshold=settings.relevance_threshold,
        temperature=settings.answer_temperature,
        max_tokens=settings.max_answer_tokens,
        guard=build_guard(settings, retriever, router),
        off_topic_override=settings.off_topic_override,
        memory=MemoryKeeper(router, settings.memory_llm_id, settings.history_token_budget)
        if settings.memory_enabled
        else None,
    )
    return Services(answerer=answerer, router=router, chunk_count=len(retriever.meta))


def build_guard(settings: Settings, retriever: Any, router: LLMRouter) -> Guard:
    mode = settings.guard_mode.lower()
    if mode not in MODES:
        logger.warning("Unknown GUARD_MODE %r; using semantic", settings.guard_mode)
        mode = "semantic"
    semantic = None
    if "semantic" in mode:
        # Reuse the search's embedding model, so routing loads nothing new.
        encoder = getattr(retriever, "encoder", None)
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(settings.embedding_model)
        semantic = SemanticRouter(sentence_encoder(encoder))
    logger.info("Guard mode: %s", mode)
    return Guard(semantic=semantic, router=router, llm_id=settings.router_llm_id, mode=mode)


def _about(settings: Settings) -> dict[str, Any]:
    from opsonafit import corpus

    sources = corpus.sources_of(corpus.load_chapters(*settings.corpus_files))
    evaluation = None
    result_path = ROOT / "results" / "retrieval.json"
    if result_path.exists():
        main = json.loads(result_path.read_text())["main"]
        evaluation = {k: main.get(k) for k in ("k", "n", "recall_at_k", "model")}
    return {"sources": sources, "retrieval_eval": evaluation}


def _history(req: AskRequest) -> list[dict[str, str]]:
    return [t.model_dump() for t in req.history]


def create_app(
    services: Services | None = None,
    settings: Settings | None = None,
    services_factory: Callable[[Settings], Services] = build_services,
) -> FastAPI:
    settings = settings or get_settings()
    limiter = SlidingWindowLimiter(
        settings.rate_limit_max_requests, settings.rate_limit_window_seconds
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or services_factory(settings)
        yield

    app = FastAPI(title="OpsonaFit", version="2.0.0", lifespan=lifespan)

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        if request.url.path.startswith("/api/ask") and not limiter.allow(
            client_key(request, settings.forwarded_hops)
        ):
            return JSONResponse(
                {"detail": "Too many questions in a short time. Wait a minute and try again."},
                status_code=429,
            )
        return await call_next(request)

    @app.get("/health")
    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        s = svc(request)
        return {
            "status": "ok",
            "chunks": s.chunk_count,
            "models": len(s.router.models()),
            "default_model": s.router.default(),
        }

    @app.get("/api/models", response_model=ModelsResponse)
    def models(request: Request) -> ModelsResponse:
        router = svc(request).router
        return ModelsResponse(
            models=[ModelOut(**m.__dict__) for m in router.models()],
            default=router.default(),
        )

    about_cache: dict[str, Any] = {}

    @app.get("/api/about")
    def about(request: Request) -> dict[str, Any]:
        if not about_cache:
            about_cache.update(_about(settings))
        return {**about_cache, "chunks": svc(request).chunk_count}

    @app.post("/api/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> dict[str, Any]:
        return svc(request).answerer.answer(
            req.question, req.k, req.llm_id, _history(req), req.memory.model_dump(), req.remember
        )

    @app.post("/api/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        answerer = svc(request).answerer
        return StreamingResponse(
            stream_events(
                lambda: answerer.run(
                    req.question,
                    req.k,
                    req.llm_id,
                    _history(req),
                    req.memory.model_dump(),
                    req.remember,
                ),
                settings.sse_keepalive_seconds,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # The React build is served from the same origin, so no CORS is needed.
    if FRONTEND_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            candidate = (FRONTEND_DIST / path).resolve()
            if path and candidate.is_file() and FRONTEND_DIST in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app
