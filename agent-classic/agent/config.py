"""Env-driven config. No defaults for required keys; fail loud."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    pinecone_api_key: str
    pinecone_index: str
    pinecone_namespace: str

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
        pinecone_api_key=_req("PINECONE_API_KEY"),
        pinecone_index=os.environ.get("PINECONE_INDEX", "nexus-analyst-classic"),
        pinecone_namespace=os.environ.get("PINECONE_NAMESPACE", "combined_demo"),
        gcp_project=_req("GCP_PROJECT"),
        bq_location=os.environ.get("BQ_LOCATION", "US"),
        bq_max_bytes_billed=int(os.environ.get("BQ_MAX_BYTES_BILLED", 1073741824)),
        bq_timeout_seconds=int(os.environ.get("BQ_TIMEOUT_SECONDS", 5)),
        vertex_project_id=_req("VERTEX_PROJECT_ID"),
        vertex_location=os.environ.get("VERTEX_LOCATION", "global"),
        model=os.environ.get("MODEL", "claude-sonnet-4-6"),
        agent_max_steps=int(os.environ.get("AGENT_MAX_STEPS", 30)),
    )
