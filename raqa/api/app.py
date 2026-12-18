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

from raqa.api.ratelimit import SlidingWindowLimiter, client_key
from raqa.api.sse import stream_events
from raqa.config import ROOT, Settings, get_settings
from raqa.llm.router import LLMRouter
from raqa.pipeline import Answerer
from raqa.schemas import AskRequest, AskResponse, ModelOut, ModelsResponse

logger = logging.getLogger("raqa.api")

FRONTEND_DIST = ROOT / "frontend" / "dist"


@dataclass
class Services:
    answerer: Answerer
    router: LLMRouter
    chunk_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def build_services(settings: Settings) -> Services:
    from raqa.llm.router import build_providers
    from raqa.retrieval.index import load_or_build
    from raqa.telemetry import configure_telemetry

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
    )
    return Services(answerer=answerer, router=router, chunk_count=len(retriever.meta))


def _about() -> dict[str, Any]:
    registry = json.loads((ROOT / "data" / "corpus_sources.json").read_text())
    corpora = [
        {k: c.get(k) for k in ("source_title", "source_url", "license", "license_url")}
        for c in registry["corpora"]
        if c.get("included_in_canonical_corpus")
    ]
    unique = {c["source_url"]: c for c in corpora}
    evaluation = None
    eval_path = ROOT / "eval" / "retrieval_eval.json"
    if eval_path.exists():
        raw = json.loads(eval_path.read_text())
        evaluation = {k: raw.get(k) for k in ("k", "n", "recall_at_k", "model", "note")}
    return {"sources": list(unique.values()), "retrieval_eval": evaluation}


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

    app = FastAPI(title="Nutrition RAQA", version="2.0.0", lifespan=lifespan)

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        if request.url.path.startswith("/api/ask") and not limiter.allow(client_key(request)):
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

    @app.get("/api/about")
    def about(request: Request) -> dict[str, Any]:
        return {**_about(), "chunks": svc(request).chunk_count}

    @app.post("/api/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> dict[str, Any]:
        return svc(request).answerer.answer(req.question, req.k, req.llm_id)

    @app.post("/api/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        answerer = svc(request).answerer
        return StreamingResponse(
            stream_events(
                lambda: answerer.run(req.question, req.k, req.llm_id),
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
