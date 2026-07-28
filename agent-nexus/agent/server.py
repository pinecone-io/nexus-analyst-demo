"""FastAPI HTTP server with SSE streaming endpoint.

Endpoints:
    GET  /livez          — liveness
    POST /agent/stream   — body either:
        { "question": "..." }
        { "messages": [{"role": "user"|"assistant", "content": "..."}] }
        → SSE stream of agent events

Cloud Run target. Browser connects directly via signed bearer JWT (verified here).
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import replace

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.agent import run_events
from agent.config import load


class QueryBody(BaseModel):
    # Either a one-shot question or full conversation history.
    question: str | None = None
    messages: list[dict] | None = None
    user_email: str | None = None
    session_id: str | None = None
    # Per-request overrides; resolved server-side by the web proxy.
    nexus_context_id: str | None = None
    gcp_project: str | None = None
    nexus_query_model: str | None = None
    nexus_query_max_steps: int | None = None
    nexus_query_thinking: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Validate config on boot — fail loud if env is broken.
    load()
    yield


app = FastAPI(lifespan=lifespan)


def _verify_bearer(request: Request) -> None:
    """Bearer auth via STREAM_SHARED_SECRET (constant-time compare).

    Set by deploy script; matched by the Vercel proxy. Unset = open (dev only).
    """
    import hmac

    shared = os.environ.get("STREAM_SHARED_SECRET")
    if not shared:
        return

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = auth.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, shared):
        raise HTTPException(status_code=401, detail="invalid token")


@app.get("/livez")
async def livez():
    return {"status": "ok"}


@app.post("/agent/stream")
async def agent_stream(body: QueryBody, request: Request):
    _verify_bearer(request)

    seed: str | list[dict]
    if body.messages:
        cleaned = []
        for m in body.messages:
            if not isinstance(m, dict):
                continue
            if m.get("role") not in ("user", "assistant"):
                continue
            content = m.get("content")
            if isinstance(content, str):
                if not content.strip():
                    continue
            elif isinstance(content, list):
                if not content:
                    continue
            else:
                continue
            cleaned.append({"role": m["role"], "content": content})
        if not cleaned or cleaned[-1]["role"] != "user":
            raise HTTPException(
                status_code=400,
                detail="`messages` must end with a user turn",
            )
        seed = cleaned
    elif body.question and body.question.strip():
        seed = body.question.strip()
    else:
        raise HTTPException(
            status_code=400,
            detail="provide either `question` or `messages`",
        )

    base_cfg = load()
    overrides: dict = {}
    if body.nexus_context_id:
        overrides["nexus_context_id"] = body.nexus_context_id
    if body.gcp_project:
        overrides["gcp_project"] = body.gcp_project
    if body.nexus_query_model:
        overrides["nexus_query_model"] = body.nexus_query_model
    if body.nexus_query_max_steps is not None:
        overrides["nexus_query_max_steps"] = body.nexus_query_max_steps
    if body.nexus_query_thinking:
        overrides["nexus_query_thinking"] = body.nexus_query_thinking
    cfg = replace(base_cfg, **overrides) if overrides else base_cfg

    queue: asyncio.Queue = asyncio.Queue()
    SENTINEL = object()

    def _producer() -> None:
        try:
            for event in run_events(seed, cfg=cfg, user_email=body.user_email, session_id=body.session_id):
                queue.put_nowait(event)
        except Exception as e:
            queue.put_nowait({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            queue.put_nowait(SENTINEL)

    async def event_generator():
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, _producer)
        while True:
            event = await queue.get()
            if event is SENTINEL:
                break
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
