"""Nexus REST wrapper — submits queries to /knowql, returns rendered markdown context."""

from __future__ import annotations

import httpx


class NexusClient:
    def __init__(self, base_url: str, api_key: str, context_slug: str):
        self.api_url = base_url.rstrip("/")
        # /knowql is hosted off the root domain, not under /api/v0
        if self.api_url.endswith("/api/v0"):
            self.knowql_url = self.api_url[: -len("/api/v0")] + "/knowql"
        else:
            self.knowql_url = f"{self.api_url}/knowql"
        self.context_slug = context_slug
        self._client = httpx.Client(timeout=120)
        self._token = self._login(api_key)

    def _login(self, api_key: str) -> str:
        r = self._client.post(f"{self.api_url}/auth/login", json={"api_key": api_key})
        r.raise_for_status()
        return r.json()["token"]

    def query(self, instruction: str, timeout_s: int = 60) -> str:
        body = {"scope": [self.context_slug], "ask": instruction, "timeout_seconds": timeout_s}
        headers = {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}
        r = self._client.post(self.knowql_url, headers=headers, json=body, timeout=timeout_s)
        r.raise_for_status()
        data = r.json()
        state = data.get("state")
        if state != "completed":
            if state in ("failed", "cancelled"):
                raise RuntimeError(
                    f"Nexus query {state}: {data.get('error') or 'no error message'}"
                )
            raise RuntimeError(
                f"Nexus query unexpected state {state!r}: {str(data)[:200]}"
            )
        return _render_output(data.get("output") or {})

    def close(self) -> None:
        self._client.close()


def _render_output(output: dict) -> str:
    import json as _json

    answer = output.get("answer")
    citations = output.get("citations") or []
    sources = output.get("sources_used") or []

    parts: list[str] = []
    if isinstance(answer, str):
        parts.append(answer.strip())
    elif answer is None:
        parts.append("(no answer)")
    else:
        parts.append("```json\n" + _json.dumps(answer, indent=2, default=str) + "\n```")

    if citations:
        parts.append("\n**Citations**")
        for i, c in enumerate(citations, 1):
            f = (c or {}).get("file") or {}
            name = f.get("name") or f.get("path") or "?"
            parts.append(f"- [c{i}] {name}")
    elif sources:
        parts.append("\n**Sources**: " + ", ".join(sources))

    return "\n".join(parts)
