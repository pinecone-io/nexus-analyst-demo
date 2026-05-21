"""Tool definitions + dispatch (classic baseline agent).

Six tools:
- search_schema      — semantic search over BigQuery schema dumps
- search_docs        — semantic search over upstream dataset documentation
- search_notebooks   — semantic search over public notebooks demonstrating idioms
- run_sql            — execute read-only BigQuery SQL with safety rails
- get_schema         — inspect a BQ table's columns
- generate_chart     — emit a declarative chart spec for the UI to render (cap: 3 per run)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from agent.config import Config
from agent.connectors.bq import ROW_HARD_LIMIT, SqlTimeoutError, SqlValidationError, get_schema, run_sql
from agent.connectors.pinecone import PineconeClient


# Hardcoded top_k for all search tools — keeps baseline behaviour predictable
# and removes a knob the LLM could over-/under-tune.
SEARCH_TOP_K = 15


SCHEMA_ADAPTERS = ["bq_schema", "nyc_open_data", "gcp_pipelines"]
DOCS_ADAPTERS = [
    "tlc_docs", "noaa_docs", "synthetic", "overview", "wikipedia", "github_repo",
    # Acme demo adapter types
    "glossary", "slack_thread", "gong_call", "notion_runbook", "dbt_model",
    "query_log", "postmortem",
]
NOTEBOOK_ADAPTERS = ["github_notebook"]

# Hard cap on charts per agent run.
MAX_CHARTS_PER_RUN = 3


TOOL_SCHEMAS: list[dict] = [
    {
        "name": "search_schema",
        "description": f"Semantic search over BigQuery schema dumps. Returns column names, types, and partition info for tables in the BQ mirror. Use BEFORE writing SQL — schema dumps are the ground truth for which columns actually exist. Returns top-{SEARCH_TOP_K} reranked hits (fixed, no top_k param).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What schema info you need (e.g. 'yellow taxi trip columns', 'NOAA station fields')."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_docs",
        "description": f"Semantic search over upstream dataset documentation (TLC PDFs, NOAA READMEs, landing pages). Source for code mappings, units, missing-value sentinels, historical introduction dates. Returns top-{SEARCH_TOP_K} reranked hits (fixed, no top_k param).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What documentation you need (e.g. 'payment type codes', 'NOAA temperature sentinel value')."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_notebooks",
        "description": f"Semantic search over public notebooks. Source for canonical query idioms (wildcard partition filters, join patterns, station lookups). May also encode dataset lore — corroborate against schema/docs before trusting. Returns top-{SEARCH_TOP_K} reranked hits (fixed, no top_k param).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What query pattern or idiom you need (e.g. 'wildcard partition filter for yellow taxi', 'NOAA station join')."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "run_sql",
        "description": (
            "Execute a read-only BigQuery SELECT. The query is wrapped in a CTE "
            f"with a hard `LIMIT {ROW_HARD_LIMIT}` cap on rows returned — your own "
            f"LIMIT is preserved but the {ROW_HARD_LIMIT}-row ceiling is always "
            "enforced. 1 GB billed-bytes cap, 5s timeout (timeout = hard fail, "
            "tool returns SQL_TIMEOUT). On row truncation, `truncated: true` and "
            "`truncated_reason` explain explicitly — do NOT treat truncated results "
            "as the complete dataset. Prefer aggregations (GROUP BY / SUM / AVG / "
            f"COUNT / PERCENTILE) over full-table dumps; if you need >{ROW_HARD_LIMIT} "
            "rows you almost certainly want an aggregation instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "Single SELECT (or WITH ... SELECT) BigQuery SQL. Will be wrapped + capped."}
            },
            "required": ["sql"],
        },
    },
    {
        "name": "get_schema",
        "description": "Return columns for a fully-qualified BigQuery table (project.dataset.table).",
        "input_schema": {
            "type": "object",
            "properties": {
                "table": {"type": "string", "description": "Fully-qualified table name."}
            },
            "required": ["table"],
        },
    },
    {
        "name": "generate_chart",
        "description": (
            "Emit a chart spec that the UI renders natively (interactive, theme-aware). "
            "Pass row data as an array of objects, each with an `x` field (the category/time axis) plus one or more numeric series fields. "
            "IMPORTANT: when charting SQL results, you MUST rename the category column to `x` — the tool does not auto-detect it. "
            "E.g. SQL returns `[{snapshot_date: '2025-06-30', nrr: 0.87}, ...]` → pass `data: [{x: '2025-06-30', nrr: 0.87}, ...]`. "
            "Returns a short confirmation. The chart appears inline in the UI."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["bar", "line", "area", "scatter"],
                    "description": "Chart type.",
                },
                "title": {"type": "string", "description": "Chart title."},
                "x_label": {"type": "string", "description": "X-axis label."},
                "y_label": {"type": "string", "description": "Y-axis label."},
                "data": {
                    "type": "array",
                    "description": (
                        "Row objects. Each row MUST have an `x` key (string or number) plus one or more numeric series keys. "
                        "Rename the SQL category column to `x` before passing — the tool will NOT pick it up by another name like `date`, `month`, `snapshot_date`, etc. "
                        'Example single-series: [{"x": "2019", "trips": 84000000}, {"x": "2020", "trips": 24000000}]. '
                        'Example multi-series: [{"x": "2019", "yellow": 84000000, "green": 12000000}, ...].'
                    ),
                    "items": {"type": "object"},
                },
                "series": {
                    "type": "array",
                    "description": "Names of the numeric fields to plot. Defaults to all non-`x` keys present in the first row.",
                    "items": {"type": "string"},
                },
            },
            "required": ["type", "data"],
        },
    },
]


@dataclass
class ToolContext:
    cfg: Config
    pc: PineconeClient
    chart_count: int = 0


def _search(ctx: ToolContext, args: dict, adapters: list[str]) -> str:
    hits = ctx.pc.search(args["query"], adapter_in=adapters, top_k=SEARCH_TOP_K)
    return PineconeClient.format_hits(hits)


def _tool_search_schema(ctx: ToolContext, args: dict) -> str:
    return _search(ctx, args, SCHEMA_ADAPTERS)


def _tool_search_docs(ctx: ToolContext, args: dict) -> str:
    return _search(ctx, args, DOCS_ADAPTERS)


def _tool_search_notebooks(ctx: ToolContext, args: dict) -> str:
    return _search(ctx, args, NOTEBOOK_ADAPTERS)


def _tool_run_sql(ctx: ToolContext, args: dict) -> str:
    try:
        result = run_sql(
            args["sql"],
            project=ctx.cfg.gcp_project,
            location=ctx.cfg.bq_location,
            max_bytes_billed=ctx.cfg.bq_max_bytes_billed,
            timeout_seconds=ctx.cfg.bq_timeout_seconds,
        )
    except SqlValidationError as e:
        return f"SQL_VALIDATION_ERROR: {e}"
    except SqlTimeoutError as e:
        return f"SQL_TIMEOUT: {e}"
    payload: dict = {
        "schema": result.schema,
        "rows": result.rows,
        "total_rows": result.total_rows,
        "bytes_billed": result.bytes_billed,
        "truncated": result.truncated,
        "row_hard_limit": result.row_hard_limit,
    }
    if result.truncated:
        payload["truncated_reason"] = result.truncated_reason
    return json.dumps(payload, default=str)


def _tool_get_schema(ctx: ToolContext, args: dict) -> str:
    return json.dumps(
        get_schema(args["table"], project=ctx.cfg.gcp_project, location=ctx.cfg.bq_location)
    )


def _tool_generate_chart(ctx: ToolContext, args: dict) -> str:
    if ctx.chart_count >= MAX_CHARTS_PER_RUN:
        return (
            f"ERROR: chart cap reached ({MAX_CHARTS_PER_RUN} per run). Fold "
            "any further breakdowns into the final markdown answer as tables "
            "instead of generating another chart."
        )

    chart_type = args.get("type")
    if chart_type not in {"bar", "line", "area", "scatter"}:
        return f"ERROR: unsupported chart type {chart_type!r} (use bar/line/area/scatter)"

    data = args.get("data")
    if not isinstance(data, list) or not data:
        return "ERROR: `data` must be a non-empty array of row objects"
    if not all(isinstance(row, dict) and "x" in row for row in data):
        sample_keys = sorted({k for row in data if isinstance(row, dict) for k in row.keys()})
        return (
            "ERROR: every row in `data` must have an `x` field. "
            "If your rows came from SQL, rename the category column to `x` before passing. "
            f"Got rows with keys: {sample_keys}. "
            "Fix: rebuild data as `[{\"x\": <category-value>, <series>: <number>, ...}, ...]` and retry."
        )

    series = args.get("series")
    if series is None:
        first = data[0]
        series = [k for k in first.keys() if k != "x"]
    if not series:
        return "ERROR: no numeric series detected (need at least one non-`x` key)"

    ctx.chart_count += 1
    return json.dumps(
        {
            "rendered": True,
            "type": chart_type,
            "rows": len(data),
            "series": series,
            "title": args.get("title", ""),
            "chart_index": ctx.chart_count,
            "remaining": MAX_CHARTS_PER_RUN - ctx.chart_count,
        }
    )


HANDLERS: dict[str, Callable[[ToolContext, dict], str]] = {
    "search_schema": _tool_search_schema,
    "search_docs": _tool_search_docs,
    "search_notebooks": _tool_search_notebooks,
    "run_sql": _tool_run_sql,
    "get_schema": _tool_get_schema,
    "generate_chart": _tool_generate_chart,
}


def execute_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> str:
    handler = HANDLERS.get(name)
    if handler is None:
        return f"ERROR: unknown tool {name!r}"
    try:
        return handler(ctx, args)
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"
