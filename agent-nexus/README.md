# agent-nexus

Hero analytics agent — one retrieval tool over a Nexus context.

> One SDK call for retrieval. No embedding pipeline, no chunker, no rerank stack, no eval harness in this repo.

Pair with [`agent-classic/`](../agent-classic/) (same agent loop, traditional
chunked retrieval over Pinecone) to see what Nexus replaces.

## Why this exists

If your data lives in a DWH and your business context is curated by Nexus, the
agent collapses to:

```
loop:
  llm.complete(messages, tools)
  if tool_use: dispatch -> append result
  else: return final answer
```

That's the whole pattern. The retrieval tool (`nexus_query`) hands the agent a
prose answer assembled from the curated corpus — no chunk wrangling on this side.

## Tools

| Tool | Purpose |
|---|---|
| `nexus_query` | Ask Nexus for curated context (table names, columns, patterns, pitfalls) |
| `run_sql` | Execute read-only BigQuery SQL with safety rails |
| `get_schema` | Inspect a BigQuery table's columns directly |
| `generate_chart` | Emit a chart spec the UI renders natively |

## Safety rails on `run_sql`

- Read-only IAM (enforced outside code)
- `maximumBytesBilled` cap: **1 GB**
- Query timeout: **5s** (timeout = hard fail, returns `SQL_TIMEOUT`)
- **1000-row hard ceiling** — user SQL is wrapped in a CTE
  `WITH __user_query AS (...) SELECT * FROM __user_query LIMIT 1001`.
  Returning 1001 rows means truncation; payload sets `truncated: true` +
  `truncated_reason` and the agent is instructed not to treat the data
  as complete.
- Rejects anything that isn't a single SELECT (or `WITH ... SELECT`) via `sqlglot` AST

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
cp .env.example .env
# fill in NEXUS_API_KEY, NEXUS_CONTEXT_ID, GCP_PROJECT
gcloud auth application-default login
```

LLM is **Claude via Vertex AI** — no separate Anthropic key. The Cloud Run /
local service account needs `roles/aiplatform.user` plus `bigquery.user` on
the demo project.

## Run

```bash
python -m agent "How many yellow taxi trips were there in March 2023?"
python -m agent "What's the average tip percentage on credit-card trips in 2019?"
```

## Layout

```
agent/
├── agent.py            # main loop + system prompt
├── tools.py            # tool schemas + dispatch
├── server.py           # FastAPI SSE endpoint (Cloud Run target)
├── run_log.py          # GCS structured logging
├── connectors/
│   ├── nexus.py        # Nexus REST wrapper
│   ├── bq.py           # BigQuery executor + safety rails
│   └── llm.py          # Claude via Vertex AI
├── config.py           # env loading
└── __main__.py         # CLI entry
```

## Deploy

```bash
GCP_PROJECT=your-gcp-project \
NEXUS_CONTEXT_ID=<uuid> \
bash ../infra/deploy_nexus.sh
```

The Nexus context this agent reads from is built by the
[`nexus-analyst-demo-ingest`](https://github.com/pinecone-io/nexus-analyst-demo-ingest)
repo (sources, `build.md`, eval set, uploader).
