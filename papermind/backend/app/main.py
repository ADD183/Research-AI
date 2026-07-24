from __future__ import annotations

from fastapi import FastAPI

from app.api.v1.routes import auth, chat, eval, graph, papers, search
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import init_db
from app.generation.llm_client import LLMClient


settings = get_settings()
configure_logging()
init_db()

app = FastAPI(title="PaperMind API", version="0.1.0")
app.include_router(auth.router, prefix=settings.api_v1_prefix)
app.include_router(chat.router, prefix=settings.api_v1_prefix)
app.include_router(eval.router, prefix=settings.api_v1_prefix)
app.include_router(graph.router, prefix=settings.api_v1_prefix)
app.include_router(papers.router, prefix=settings.api_v1_prefix)
app.include_router(search.router, prefix=settings.api_v1_prefix)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env}


@app.get(f"{settings.api_v1_prefix}/health")
def health_v1() -> dict[str, str]:
    return {"status": "ok", "version": "v1"}


@app.get("/health/llm")
async def health_llm() -> dict[str, str | bool]:
    llm = LLMClient()
    status = await llm.health()
    return {
        "provider": status.provider,
        "model": status.model,
        "reachable": status.reachable,
        "message": status.message,
    }
