"""FastAPI entrypoint for the Night Watch real-time fraud rule engine."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.session import SessionManager
from src.validation import ValidationError, validate_event


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {val}")


def create_app() -> FastAPI:
    """Create a fresh Night Watch FastAPI application."""
    application = FastAPI(title="Night Watch API", version="1.0.0")
    manager = SessionManager()
    application.state.manager = manager

    @application.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @application.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        raw_body = await request.body()
        try:
            payload: Any = json.loads(
                raw_body.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except Exception:
            return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

        try:
            event = validate_event(payload)
        except ValidationError as exc:
            return JSONResponse(status_code=400, content={"error": exc.code})

        session, err_code = manager.get_or_create_session(event)
        if err_code is not None or session is None:
            return JSONResponse(status_code=400, content={"error": err_code})

        status, body = await session.handle(event)
        return JSONResponse(status_code=status, content=body)

    return application


app = create_app()
