"""REST API for CardWise.

The API is stateless: each /api/chat call loads the session's dialogue state
from SQLite, runs one turn, and saves it back. That keeps a restart of the
server from losing a conversation and lets several clients (web page, curl,
tests) talk to the same session.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from cardwise import __version__, config
from cardwise.bootstrap import build_manager
from cardwise.dialogue.state import DialogueState


class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="Omit to start a new session")
    message: str = Field(..., max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: str
    phase: str
    actions: List[Dict[str, Any]]
    nlu: Dict[str, Any]
    state: Dict[str, Any]
    latency_ms: float


class SessionResponse(BaseModel):
    session_id: str
    reply: str
    state: Dict[str, Any]


def create_app(db_path: Optional[Union[str, Path]] = None, failing_issuers: Optional[Iterable[str]] = None) -> FastAPI:
    manager, storage = build_manager(db_path, failing_issuers)
    app = FastAPI(title="CardWise - Credit Card Product Advisor", version=__version__,
                  description="Group 153, Conversational AI Assignment 1 (Phase I)")
    app.state.manager = manager
    app.state.storage = storage

    def _load(session_id: str) -> DialogueState:
        data = storage.load_session(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id {session_id}")
        return DialogueState.from_dict(data)

    def _new_session() -> DialogueState:
        state = manager.new_state(uuid.uuid4().hex[:12])
        storage.save_session(state.session_id, state.to_dict())
        return state

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "version": __version__, "catalog_version": manager.catalog.version,
                "cards": len(manager.catalog.cards), "terms_clauses": len(manager.retriever.clauses)}

    @app.post("/api/sessions", response_model=SessionResponse)
    def new_session() -> SessionResponse:
        state = _new_session()
        return SessionResponse(session_id=state.session_id, reply=manager.greeting(), state=state.to_dict())

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        state = _load(req.session_id) if req.session_id else _new_session()
        t0 = time.perf_counter()
        result = manager.handle(state, req.message)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        storage.save_session(state.session_id, state.to_dict())
        storage.log_turn(state.session_id, state.turn_count, req.message, result.reply, result.intent, latency)
        return ChatResponse(session_id=state.session_id, reply=result.reply, intent=result.intent, phase=result.phase,
                            actions=result.actions, nlu=result.nlu, state=state.to_dict(), latency_ms=latency)

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> Dict[str, Any]:
        state = _load(session_id)
        return {"state": state.to_dict(), "turns": storage.get_turns(session_id)}

    @app.get("/api/cards")
    def list_cards() -> List[Dict[str, Any]]:
        return [{"card_id": c.card_id, "name": c.name, "issuer": c.issuer, "annual_fee": c.annual_fee,
                 "status": c.status} for c in manager.catalog.all()]

    @app.get("/api/cards/{card_id}")
    def get_card(card_id: str) -> Dict[str, Any]:
        card = manager.catalog.get(card_id)
        if card is None:
            raise HTTPException(status_code=404, detail=f"No card with id {card_id}")
        clauses = [c.__dict__ for c in manager.retriever.clauses_for(card.card_id)]
        return {"card": card.__dict__, "terms": clauses}

    @app.get("/api/applications/{app_id}")
    def get_application(app_id: str) -> Dict[str, Any]:
        record = manager.gateway.get_application(app_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"No application {app_id}")
        return record

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(config.WEB_DIR / "index.html")

    return app
