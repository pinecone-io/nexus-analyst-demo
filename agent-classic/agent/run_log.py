"""Per-run structured GCS logging.

Mirrors the shape of data-agent's logging_gcs.RunLogger (one JSON object per
run at `gs://{LOG_BUCKET}/runs-{env}/{run_id}.json`) but stripped to what this
thin agent actually emits: lifecycle, tool calls, llm responses, final answer.

Disabled silently if `LOG_BUCKET` is not set.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

try:
    from google.cloud import storage
except ImportError:
    storage = None


def new_run_id(prefix: str = "cli") -> str:
    return f"{prefix}-{secrets.token_hex(8)}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunLogger:
    run_id: str
    bucket: str | None = None
    env: str = "dev"
    _data: dict[str, Any] = field(default_factory=dict)
    _start_time: float = 0.0
    _step: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.bucket = self.bucket or os.environ.get("LOG_BUCKET")
        self.env = os.environ.get("DEPLOY_ENV", self.env)

    @property
    def enabled(self) -> bool:
        return bool(self.bucket and storage is not None)

    def start(
        self,
        question: str,
        agent: str = "classic-analyst",
        session_id: str | None = None,
        interface: str = "cli",
        user_email: str | None = None,
    ) -> None:
        self._start_time = time.time()
        self._data = {
            "run_id": self.run_id,
            "session_id": session_id,
            "agent": agent,
            "interface": interface,
            "environment": self.env,
            "started_at": _now(),
            "question": question,
            "user_email": user_email,
            "steps": [],
            "answer": None,
            "ended_at": None,
            "duration_ms": None,
            "error": None,
        }

    def step_start(self, step_index: int, model: str) -> None:
        self._step = {
            "step": step_index,
            "model": model,
            "started_at": _now(),
            "tool_calls": [],
            "llm_response": None,
        }
        self._data.setdefault("steps", []).append(self._step)

    def tool_call(
        self,
        tool: str,
        params: dict[str, Any],
        result_preview: str,
        duration_ms: float,
        success: bool = True,
    ) -> None:
        if self._step is None:
            return
        self._step["tool_calls"].append(
            {
                "tool": tool,
                "params": params,
                "result_preview": result_preview,
                "success": success,
                "duration_ms": round(duration_ms, 2),
                "timestamp": _now(),
            }
        )

    def llm_response(self, text: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        if self._step is None:
            return
        self._step["llm_response"] = text
        self._step["input_tokens"] = input_tokens
        self._step["output_tokens"] = output_tokens

    def answer(self, text: str) -> None:
        self._data["answer"] = {"text": text, "timestamp": _now()}

    def error(self, message: str) -> None:
        self._data["error"] = {"message": message, "timestamp": _now()}

    def end(self) -> None:
        self._data["ended_at"] = _now()
        self._data["duration_ms"] = round((time.time() - self._start_time) * 1000, 2)

    def flush(self) -> str | None:
        if not self.enabled:
            return None
        if self._data.get("ended_at") is None:
            self.end()
        prefix = "runs" if self.env == "production" else f"runs-{self.env}"
        path = f"{prefix}/{self.run_id}.json"
        try:
            client = storage.Client()
            bucket = client.bucket(self.bucket)
            blob = bucket.blob(path)
            blob.upload_from_string(
                json.dumps(self._data, default=str) + "\n",
                content_type="application/json",
            )
            return f"gs://{self.bucket}/{path}"
        except Exception as e:
            from agent.log_util import log as _log
            _log(f"[log✗] upload failed: {e}")
            return None
