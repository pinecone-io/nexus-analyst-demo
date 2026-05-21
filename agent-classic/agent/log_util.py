"""Run-scoped stderr logger. Every line is `[ts] [run_id] msg` for traceability."""
from __future__ import annotations

import sys
from contextvars import ContextVar
from datetime import datetime

_run_id: ContextVar[str] = ContextVar("run_id", default="-")


def set_run_id(run_id: str) -> None:
    _run_id.set(run_id)


def get_run_id() -> str:
    return _run_id.get()


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] [{_run_id.get()}] {msg}", file=sys.stderr, flush=True)
