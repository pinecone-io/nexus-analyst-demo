# agent-classic

Classic baseline analytics agent — chunked retrieval over Pinecone.

The deliberate foil to [`agent-nexus/`](../agent-nexus/). Same agent loop,
same BigQuery executor, same chart generator. The retrieval substrate is the
only deliberate difference.

## Why this exists

To make the Nexus comparison concrete. This is what a competent engineer
ships without Nexus: a Pinecone index, a chunker, per-source-type search
tools, and an agent that has to plan retrieval across multiple adapters.

> **Note**: `agent-classic/` is intentionally a baseline. Optimizations that
> close the comparison gap are out of scope.

## Tools

| Tool | Purpose |
|---|---|
| `search_schema` | Semantic search over BigQuery schema dumps (column names, types, partitions) |
| `search_docs` | Semantic search over upstream documentation (code mappings, units, sentinels) |
| `search_notebooks` | Semantic search over public notebooks (canonical query idioms) |
| `run_sql` | Execute read-only BigQuery SQL with safety rails |
| `get_schema` | Inspect a BigQuery table's columns directly |
| `generate_chart` | Emit a chart spec the UI renders natively |

The three `search_*` tools all hit the same Pinecone index, filtered by
`adapter` metadata. Each search is hard-capped at `top_k=15` (no caller
override). The agent must plan which adapters to query for each question —
schema dumps for column names, docs for code mappings, notebooks for query
patterns.

## Safety rails on `run_sql`

Same as `agent-nexus/`: read-only IAM, **1 GB billed-bytes cap**, **5s
timeout** (timeout = hard fail), **1000-row hard ceiling** (user SQL wrapped
in CTE `WITH __user_query AS (...) SELECT * FROM __user_query LIMIT 1001` so
the 1001st row is a truncation probe), sqlglot AST check (single `SELECT`
or `WITH ... SELECT` only).

## Index lifecycle

The Pinecone index is created and populated by the
[`nexus-analyst-demo-ingest`](https://github.com/pinecone-io/nexus-analyst-demo-ingest)
repo:

```bash
# One-time index creation (Pinecone CLI)
pc index create -n nexus-analyst-classic -m cosine -c aws -r us-east-1 \
    --model llama-text-embed-v2 --field_map text=content

# Chunk + upsert from the ingest repo
cd ../nexus-analyst-demo-ingest
python index_pinecone.py --dataset acme --namespace acme
# (or `--dataset nyc_taxi --dataset noaa_gsod --namespace combined_demo`
#  for the public datasets demo)
```

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
cp .env.example .env
# fill in PINECONE_API_KEY, PINECONE_INDEX, GCP_PROJECT
gcloud auth application-default login
```

## Run

```bash
python -m agent "How many yellow taxi trips were there in March 2023?"
```

## Layout

```
agent/
├── agent.py            # main loop + system prompt (parallel multi-adapter searches)
├── tools.py            # tool schemas + dispatch (3 search + 3 utility)
├── server.py           # FastAPI SSE endpoint (same shape as agent-nexus)
├── run_log.py          # GCS structured logging
├── connectors/
│   ├── pinecone.py     # Pinecone search + rerank wrapper
│   ├── bq.py           # BigQuery executor (same as agent-nexus)
│   └── llm.py          # Claude via Vertex AI (same as agent-nexus)
├── config.py           # env loading
└── __main__.py         # CLI entry
```

## Deploy

```bash
GCP_PROJECT=your-gcp-project \
bash ../infra/deploy_classic.sh
```
