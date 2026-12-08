"""TrustBench FastAPI application.

Run:  uvicorn app.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import routes_documents, routes_ops, routes_rag
from app.core.config import Settings, get_settings
from app.core.logging import get_logger, setup_logging
from app.services import build_services

log = get_logger("main")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = build_services(settings)
        yield
        app.state.services.db.close()

    app = FastAPI(
        title="TrustBench API",
        version="1.0.0",
        description=("RAG reliability & evaluation platform: ingestion, retrieval, answer evaluation, failure "
                     "attribution, ML reliability classification, prompt-injection and regression testing. "
                     "All scores are heuristic and documented in docs/EVALUATION_METHODOLOGY.md."),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"], allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}: {exc}"})

    @app.get("/api/health", tags=["System"])
    def health():
        s = app.state.services
        return {"status": "ok", "indexed_chunks": len(s.kb.store), "classifier": s.classifier.available}

    app.include_router(routes_documents.router)
    app.include_router(routes_rag.router)
    app.include_router(routes_ops.router)
    return app


app = create_app()
