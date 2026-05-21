"""Pinecone search wrapper for the classic baseline agent.

Uses an integrated-embedding index (created by the ingest pipeline). Each chunk
carries `adapter` metadata so the agent can scope searches per source type
(BigQuery schemas, dataset documentation, public notebooks).
"""

from __future__ import annotations

from dataclasses import dataclass

from pinecone import Pinecone


@dataclass
class SearchHit:
    text: str
    score: float
    source_file: str
    section: str
    adapter: str


class PineconeClient:
    def __init__(self, api_key: str, index_name: str, namespace: str):
        self._pc = Pinecone(api_key=api_key)
        self._index = self._pc.Index(index_name)
        self.namespace = namespace

    def search(
        self,
        query: str,
        adapter_in: list[str] | None = None,
        top_k: int = 6,
    ) -> list[SearchHit]:
        """Semantic search with reranking, filtered by adapter metadata."""
        query_obj: dict = {"top_k": top_k * 3, "inputs": {"text": query}}
        if adapter_in:
            query_obj["filter"] = {"adapter": {"$in": adapter_in}}

        result = self._index.search(
            namespace=self.namespace,
            query=query_obj,
            rerank={
                "model": "bge-reranker-v2-m3",
                "top_n": top_k,
                "rank_fields": ["text"],
                "parameters": {"truncate": "END"},
            },
        )

        hits: list[SearchHit] = []
        for h in result.result.hits:
            fields = h.fields if hasattr(h, "fields") else h["fields"]
            hits.append(
                SearchHit(
                    text=fields.get("text", ""),
                    score=float(h["_score"]),
                    source_file=fields.get("source_file", ""),
                    section=fields.get("section", ""),
                    adapter=fields.get("adapter", ""),
                )
            )
        return hits

    @staticmethod
    def format_hits(hits: list[SearchHit]) -> str:
        if not hits:
            return "(no matches)"
        out = []
        for i, h in enumerate(hits, 1):
            out.append(
                f"--- result {i} (score={h.score:.3f}, source={h.source_file}, section={h.section!r}) ---\n"
                f"{h.text}"
            )
        return "\n\n".join(out)
