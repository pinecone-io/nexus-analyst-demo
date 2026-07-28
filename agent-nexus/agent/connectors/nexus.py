"""Nexus REST wrapper — submits queries to the unified /query API, returns rendered markdown context."""

from __future__ import annotations

import random
import time

import httpx

# prod enforces one active query per project; a concurrent create races another
# in-flight query and gets a 409 that clears once it finishes, so retry it.
_CREATE_MAX_ATTEMPTS = 5
_RETRY_BASE_S = 1.5
_POLL_INTERVAL_S = 1.5


class NexusClient:
    def __init__(self, base_url: str, api_key: str, context_slug: str):
        self.api_url = base_url.rstrip("/")
        self.context_slug = context_slug
        self._client = httpx.Client(timeout=120)
        self._token = self._login(api_key)

    def _login(self, api_key: str) -> str:
        r = self._client.post(f"{self.api_url}/auth/login", json={"api_key": api_key})
        r.raise_for_status()
        return r.json()["token"]

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}

    def _create_query(
        self,
        instruction: str,
        model: str | None = None,
        max_steps: int | None = None,
        thinking_level: str | None = None,
        comparison_group: str | None = None,
    ) -> str:
        body = {"ask": instruction, "scope": [self.context_slug], "background": True}
        if model is not None:
            body["model"] = model
        if max_steps is not None:
            body["max_steps"] = max_steps
        if thinking_level is not None:
            body["thinking_level"] = thinking_level
        if comparison_group is not None:
            # Turns sharing this string are exempt from the per-project
            # concurrent-query cap (up to 3 parallel turns) — lets one user's
            # fan-out of nexus_query calls run concurrently instead of
            # serializing behind 409 retries below.
            body["comparison_group"] = comparison_group
        r = None
        for attempt in range(_CREATE_MAX_ATTEMPTS):
            r = self._client.post(f"{self.api_url}/query", headers=self._headers(), json=body)
            if r.status_code != 409:
                break
            if attempt < _CREATE_MAX_ATTEMPTS - 1:
                delay = _RETRY_BASE_S * (2**attempt) + random.uniform(0, _RETRY_BASE_S)
                time.sleep(delay)
        r.raise_for_status()
        return r.json()["id"]

    def query(
        self,
        instruction: str,
        timeout_s: int = 180,
        model: str | None = None,
        max_steps: int | None = None,
        thinking_level: str | None = None,
        comparison_group: str | None = None,
    ) -> str:
        query_id = self._create_query(
            instruction,
            model=model,
            max_steps=max_steps,
            thinking_level=thinking_level,
            comparison_group=comparison_group,
        )
        deadline = time.monotonic() + timeout_s
        while True:
            r = self._client.get(f"{self.api_url}/queries/{query_id}", headers=self._headers())
            r.raise_for_status()
            data = r.json()
            status = data.get("status")
            if status == "completed":
                return _render_output(data)
            if status == "failed":
                raise RuntimeError(f"Nexus query failed: {data.get('error') or 'no error message'}")
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Nexus query {query_id} timed out after {timeout_s}s (last status={status!r})"
                )
            time.sleep(_POLL_INTERVAL_S)

    def close(self) -> None:
        self._client.close()


def _answer_text(output) -> str:
    """Join the `output_text` parts of a completed query's `output` into one string."""
    if isinstance(output, str):
        return output
    parts: list[str] = []
    for item in output or []:
        for block in (item or {}).get("content") or []:
            if block.get("type") == "output_text":
                parts.append(block.get("text") or "")
    return "".join(parts)


def _citation_label(c) -> str:
    if isinstance(c, str):
        return c
    if not isinstance(c, dict):
        return str(c)
    f = c.get("file") or {}
    return (
        c.get("source")
        or c.get("title")
        or c.get("name")
        or f.get("name")
        or f.get("path")
        or c.get("path")
        or c.get("id")
        or "?"
    )


def _render_output(data: dict) -> str:
    answer = _answer_text(data.get("output")).strip()
    citations = data.get("citations") or []

    parts: list[str] = [answer or "(no answer)"]
    if citations:
        parts.append("\n**Citations**")
        for i, c in enumerate(citations, 1):
            parts.append(f"- [c{i}] {_citation_label(c)}")

    return "\n".join(parts)
