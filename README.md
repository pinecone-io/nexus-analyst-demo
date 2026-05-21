# Nexus Analyst Demo

A side-by-side analytics agent comparison.

Two agents answer the same question over the same BigQuery public datasets.
The only thing that differs is **how they retrieve context** before writing SQL.

| | `agent-nexus/` | `agent-classic/` |
|---|---|---|
| Retrieval | One tool: `nexus_query` over a Nexus context | Three tools: `search_schema`, `search_docs`, `search_notebooks` over a Pinecone index |
| Index management | None — Nexus handles curation, build, evals | Manual: chunker, embedder, indexer, eval loop |
| Source files | Uploaded to a Nexus context | Chunked + indexed into Pinecone (see `nexus-analyst-demo-ingest`) |
| Tool count | 4 | 6 |

Same agent loop, same BigQuery executor, same chart generator. The retrieval
substrate is the only deliberate difference.

## Layout

```
agent-nexus/                  hero agent — Nexus context, one retrieval tool
  agent/
    connectors/
      nexus.py                Nexus REST client
      bq.py                   BigQuery exec with safety rails
      llm.py                  Vertex AI Anthropic client
    tools.py                  4 tools (1 retrieval + 3 utility)
    agent.py                  run loop + system prompt
    server.py                 FastAPI SSE endpoint
  Dockerfile, pyproject.toml

agent-classic/                baseline agent — Pinecone, three search tools
  agent/
    connectors/
      pinecone.py             Pinecone search wrapper (semantic + rerank)
      bq.py                   (same as agent-nexus)
      llm.py                  (same as agent-nexus)
    tools.py                  6 tools (3 retrieval + 3 utility)
    agent.py                  run loop + system prompt (different retrieval workflow)
    server.py                 FastAPI SSE endpoint (same shape)
  Dockerfile, pyproject.toml

infra/
  deploy_nexus.sh             Cloud Run deploy for agent-nexus
  deploy_classic.sh           Cloud Run deploy for agent-classic
```

## What's deliberately *not* in this repo

- **Source markdown + ingest pipeline** → see [`nexus-analyst-demo-ingest`](https://github.com/pinecone-io/nexus-analyst-demo-ingest).
  That repo holds `build.md`, eval sets, license metadata, the Nexus uploader,
  and the Pinecone indexer (`index_pinecone.py`). The agents here read from
  whatever context / index those scripts produce.

- **Web UI** → private deployment in `nexus-analyst-demo-web`.

This repo is exclusively the two agent runtimes you can compare.

## Run locally

Each agent has its own venv + `.env`.

```bash
# Hero agent (Nexus)
cd agent-nexus
uv venv && source .venv/bin/activate
uv pip install -e .
cp .env.example .env   # fill in NEXUS_API_KEY + NEXUS_CONTEXT_ID
gcloud auth application-default login
uvicorn agent.server:app --port 8080
```

```bash
# Baseline agent (Pinecone)
cd agent-classic
uv venv && source .venv/bin/activate
uv pip install -e .
cp .env.example .env   # fill in PINECONE_API_KEY + PINECONE_INDEX
gcloud auth application-default login
uvicorn agent.server:app --port 8081
```

Both expose the same SSE endpoint shape — the demo web app fan-outs a single
question to both endpoints and renders both streams side by side.

## Deploy to Cloud Run

```bash
GCP_PROJECT=your-gcp-project \
NEXUS_CONTEXT_ID=<uuid> \
bash infra/deploy_nexus.sh

GCP_PROJECT=your-gcp-project \
bash infra/deploy_classic.sh
```

Each script provisions a separate Cloud Run service, with secrets read from
GCP Secret Manager. The web app proxies to both via bearer-token auth.

## License

Apache 2.0. See [LICENSE](LICENSE).

Source data licenses are tracked separately in the
[ingest repo's `NOTICE.md`](https://github.com/pinecone-io/nexus-analyst-demo-ingest/blob/main/NOTICE.md).
