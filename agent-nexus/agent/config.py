"""Env-driven config. No defaults for required keys; fail loud."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    nexus_api_url: str
    nexus_api_key: str
    nexus_context_id: str
    nexus_query_model: str
    nexus_query_max_steps: int
    nexus_query_thinking: str

    gcp_project: str
    bq_location: str
    bq_max_bytes_billed: int
    bq_timeout_seconds: int

    vertex_project_id: str
    vertex_location: str
    model: str
    agent_max_steps: int


def _req(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Missing required env var: {name}")
    return val


def load() -> Config:
    return Config(
        # /api/v0 is the full base for every Nexus call — no separate root-domain endpoint.
        nexus_api_url=os.environ.get("NEXUS_API_URL", "https://<your-nexus-host>/api/v0").rstrip("/"),
        nexus_api_key=_req("NEXUS_API_KEY"),
        nexus_context_id=_req("NEXUS_CONTEXT_ID"),
        # Omitting `model` on /query lets the API pin every tier (lite/standard/pro)
        # to the same default concrete id — passing it explicitly is the single
        # biggest lever on query latency and cost.
        nexus_query_model=os.environ.get("NEXUS_QUERY_MODEL", "gemini-3.1-flash-lite"),
        nexus_query_max_steps=int(os.environ.get("NEXUS_QUERY_MAX_STEPS", 4)),
        nexus_query_thinking=os.environ.get("NEXUS_QUERY_THINKING", "minimal"),
        gcp_project=_req("GCP_PROJECT"),
        bq_location=os.environ.get("BQ_LOCATION", "US"),
        bq_max_bytes_billed=int(os.environ.get("BQ_MAX_BYTES_BILLED", 1073741824)),
        bq_timeout_seconds=int(os.environ.get("BQ_TIMEOUT_SECONDS", 5)),
        vertex_project_id=_req("VERTEX_PROJECT_ID"),
        vertex_location=os.environ.get("VERTEX_LOCATION", "global"),
        model=os.environ.get("MODEL", "claude-sonnet-4-6"),
        agent_max_steps=int(os.environ.get("AGENT_MAX_STEPS", 30)),
    )
