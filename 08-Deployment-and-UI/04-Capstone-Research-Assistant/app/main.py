"""FastAPI server. (Serving basics: 08-Deployment-and-UI/01-FastAPI-Serving.)

Run:  uv run uvicorn app.main:app --reload     then open http://127.0.0.1:8000

Endpoints
  GET  /          the chat UI (static/index.html)
  GET  /health    liveness + configuration; never needs an API key
  POST /chat      {"thread_id", "message", "user_id"?}   -> Server-Sent Events stream
  POST /approve   {"thread_id", "decision": "approve"|"reject", "reason"?} -> SSE stream

The agent is built lazily on the first chat request, so the server starts (and /health
works) even before you have set an API key. Tests inject fakes via create_app(model=..., embeddings=...).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent import build_agent
from app.config import PROJECT_DIR, Settings
from app.knowledge import KnowledgeBase
from app.service import ChatService


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=8000)
    user_id: str = Field(default="demo-user", max_length=100)


class ApproveRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    decision: Literal["approve", "reject"]
    reason: str = Field(default="", max_length=1000)
    user_id: str = Field(default="demo-user", max_length=100)


def _sse(events: Iterator[dict]) -> Iterator[str]:
    for event in events:
        yield f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


def create_app(model=None, embeddings=None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Capstone Research Assistant", version="0.1.0")
    lock = threading.Lock()
    holder: dict[str, ChatService] = {}

    def get_service() -> ChatService:
        """Build model, knowledge base and agent once, on first use."""
        if "service" not in holder:
            with lock:
                if "service" not in holder:
                    from llm_config import get_chat_model, get_embeddings

                    try:
                        chat_model = model or get_chat_model()
                        emb = embeddings or get_embeddings()
                        kb = KnowledgeBase.load_or_build(settings.data_dir, settings.index_path, emb)
                    except Exception as exc:
                        raise HTTPException(
                            status_code=503,
                            detail=f"Model not ready ({type(exc).__name__}: {exc}). "
                            "Check LLM_MODEL / EMBEDDING_MODEL and API keys in the repo-root .env.",
                        ) from exc
                    holder["service"] = ChatService(build_agent(chat_model, kb, settings), settings)
        return holder["service"]

    app.state.get_service = get_service

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(PROJECT_DIR / "static" / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": settings.model_name if model is None else type(model).__name__,
            "embedding_model": settings.embedding_model_name if embeddings is None else type(embeddings).__name__,
            "index_built": settings.index_path.exists(),
            "agent_loaded": "service" in holder,
        }

    @app.post("/chat")
    def chat(req: ChatRequest) -> StreamingResponse:
        service = get_service()
        return StreamingResponse(_sse(service.chat(req.thread_id, req.message, req.user_id)),
                                 media_type="text/event-stream")

    @app.post("/approve")
    def approve(req: ApproveRequest) -> StreamingResponse:
        service = get_service()
        if not service.pending_actions(req.thread_id):
            raise HTTPException(status_code=409, detail="Nothing is waiting for approval in this thread.")
        return StreamingResponse(
            _sse(service.resume(req.thread_id, req.decision, req.user_id, req.reason)),
            media_type="text/event-stream",
        )

    return app


app = create_app()
