"""Claude client on Vertex AI. Thin wrapper around Anthropic SDK."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class _Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class _Response:
    content: list[_Block]
    usage: _Usage


def _parse_claude_response(resp) -> _Response:
    blocks: list[_Block] = []
    for b in resp.content:
        btype = getattr(b, "type", None)
        if btype == "text":
            blocks.append(_Block(type="text", text=b.text))
        elif btype == "tool_use":
            blocks.append(_Block(
                type="tool_use", id=b.id, name=b.name,
                input=dict(b.input) if b.input else {},
            ))
    usage = _Usage(
        input_tokens=getattr(resp.usage, "input_tokens", 0) or 0,
        output_tokens=getattr(resp.usage, "output_tokens", 0) or 0,
    )
    return _Response(content=blocks, usage=usage)


class LLMClient:
    """Claude on Vertex AI. Reuses connection across calls."""

    def __init__(self, project_id: str, location: str):
        self._project = project_id
        self._location = location
        self._client = None

    def _get(self):
        if self._client is None:
            from anthropic import AnthropicVertex
            self._client = AnthropicVertex(
                project_id=self._project, region=self._location,
            )
        return self._client

    def complete(
        self, *, model: str, system: str, messages: list[dict],
        tools: list[dict] | None = None, max_tokens: int = 4096,
    ) -> _Response:
        kwargs: dict = {
            "model": model,
            "max_tokens": max(max_tokens, 4096),
            "system": system,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            kwargs["tools"] = tools
        resp = self._get().messages.create(**kwargs)
        return _parse_claude_response(resp)
