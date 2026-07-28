"""Tool definitions + dispatch for nexus_query / run_sql / get_schema / generate_chart."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.config import Config
from agent.connectors.bq import ROW_HARD_LIMIT, SqlTimeoutError, SqlValidationError, get_schema, run_sql
from agent.connectors.nexus import NexusClient


# Hard cap on charts per agent run. The 4th generate_chart call returns an
# error so the agent must fold any extra data into the markdown answer.
MAX_CHARTS_PER_RUN = 3


TOOL_SCHEMAS: list[dict] = [
    {
        "name": "nexus_query",
        "description": "Ask the Nexus context for curated knowledge needed to answer a question. Returns a markdown answer assembled from the corpus. Use this BEFORE writing SQL — it reveals table names, column names, query patterns, and pitfalls.",
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Natural-language question describing what context you need."}
            },
            "required": ["question"],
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
    nexus: NexusClient
    chart_count: int = 0
    # Shared by every nexus_query call within one user turn, distinct across
    # turns — exempts this turn's parallel fan-out from the per-project
    # concurrent-query cap. Set by the caller (one per run_events() call).
    comparison_group: str | None = None


def _tool_nexus_query(ctx: ToolContext, args: dict) -> str:
    return ctx.nexus.query(
        args["question"],
        model=ctx.cfg.nexus_query_model,
        max_steps=ctx.cfg.nexus_query_max_steps,
        thinking_level=ctx.cfg.nexus_query_thinking,
        comparison_group=ctx.comparison_group,
    )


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
    "nexus_query": _tool_nexus_query,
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
