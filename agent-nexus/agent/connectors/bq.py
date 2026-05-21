"""BigQuery executor with safety rails.

- Read-only IAM enforced outside code (service account perms).
- maximumBytesBilled cap.
- Hard 5s timeout (or whatever timeout_seconds is set to).
- User SQL is wrapped in a CTE with `LIMIT 1000` — guarantees ≤1000 rows
  regardless of the user's own LIMIT clause. Detection: query for 1001 rows;
  if 1001 come back, the underlying query had more, set `truncated=True`.
- sqlglot AST: reject anything not a single SELECT (or WITH ... SELECT).
- On timeout: raise SqlTimeoutError so the agent gets a clear error string.
"""

from __future__ import annotations

import concurrent.futures
import json
from dataclasses import dataclass

import sqlglot
import sqlglot.expressions as sgx
from google.api_core import exceptions as gapi_exc
from google.cloud import bigquery


# Hard cap on rows returned from a single run_sql call. The user SQL is wrapped
# in a CTE so this limit is enforced regardless of any LIMIT in the user SQL.
ROW_HARD_LIMIT = 1000


@dataclass
class SqlResult:
    rows: list[dict]
    schema: list[dict]
    total_rows: int  # rows actually returned (≤ ROW_HARD_LIMIT)
    bytes_billed: int
    truncated: bool
    truncated_reason: str  # "" if not truncated, else explanation
    row_hard_limit: int  # so the LLM sees the cap value


class SqlValidationError(ValueError):
    pass


class SqlTimeoutError(TimeoutError):
    pass


def _validate(sql: str) -> str:
    """Parse SQL. Reject non-SELECT. Return original SQL (unmodified)."""
    try:
        parsed = sqlglot.parse(sql, dialect="bigquery")
    except sqlglot.errors.ParseError as e:
        raise SqlValidationError(f"SQL parse failed: {e}") from e
    if len(parsed) != 1 or parsed[0] is None:
        raise SqlValidationError("SQL must be a single statement")
    expr = parsed[0]

    select = expr.find(sgx.Select)
    if select is None or not isinstance(expr, (sgx.Select, sgx.With)):
        raise SqlValidationError("SQL must be a SELECT (or WITH ... SELECT)")
    return sql.strip().rstrip(";")


def _wrap_with_hard_limit(user_sql: str, probe_limit: int) -> str:
    """Wrap user SQL in a CTE and force LIMIT `probe_limit`.

    We use `probe_limit = ROW_HARD_LIMIT + 1` so we can detect whether the
    underlying query had more rows than the hard cap.
    """
    return (
        "WITH __user_query AS (\n"
        f"{user_sql}\n"
        ")\n"
        f"SELECT * FROM __user_query LIMIT {probe_limit}"
    )


def run_sql(
    sql: str,
    *,
    project: str,
    location: str,
    max_bytes_billed: int,
    timeout_seconds: int,
    max_payload_bytes: int = 50_000,
) -> SqlResult:
    user_sql = _validate(sql)
    probe_limit = ROW_HARD_LIMIT + 1  # +1 row used as a "did we hit the cap" probe
    wrapped = _wrap_with_hard_limit(user_sql, probe_limit)

    client = bigquery.Client(project=project, location=location)
    job_config = bigquery.QueryJobConfig(
        maximum_bytes_billed=max_bytes_billed,
        use_query_cache=True,
    )

    try:
        job = client.query(wrapped, job_config=job_config, timeout=timeout_seconds)
        iterator = job.result(timeout=timeout_seconds)
    except (concurrent.futures.TimeoutError, gapi_exc.DeadlineExceeded, TimeoutError) as e:
        raise SqlTimeoutError(
            f"Query exceeded {timeout_seconds}s timeout. "
            f"Narrow the scope (smaller date range, more aggressive aggregation, "
            f"or sample) and retry. Original error: {type(e).__name__}: {e}"
        ) from e

    schema = [{"name": f.name, "type": f.field_type, "mode": f.mode} for f in iterator.schema]

    rows: list[dict] = []
    for row in iterator:
        rows.append(dict(row.items()))

    # Detect hard-limit truncation: we asked for ROW_HARD_LIMIT+1 rows; if we got
    # ROW_HARD_LIMIT+1 back, the underlying query had at least one more row.
    hit_row_cap = len(rows) > ROW_HARD_LIMIT
    truncated_reason = ""
    if hit_row_cap:
        rows = rows[:ROW_HARD_LIMIT]
        truncated_reason = (
            f"Row hard limit hit: only the first {ROW_HARD_LIMIT} rows are shown — "
            f"the underlying query produced MORE rows than this. The data is NOT "
            f"complete. Re-issue with a tighter WHERE filter, an aggregation "
            f"(GROUP BY / SUM / AVG / COUNT), or paginate."
        )

    # Payload byte truncation (separate concern from row count)
    payload = json.dumps(rows, default=str)
    if len(payload) > max_payload_bytes:
        keep = []
        running = 0
        for r in rows:
            s = json.dumps(r, default=str)
            if running + len(s) > max_payload_bytes:
                break
            keep.append(r)
            running += len(s)
        rows = keep
        if not truncated_reason:
            truncated_reason = (
                f"Payload byte cap ({max_payload_bytes} bytes) hit — only the "
                f"first {len(rows)} rows are shown. Project fewer columns or "
                f"aggregate to reduce row size."
            )

    return SqlResult(
        rows=rows,
        schema=schema,
        total_rows=len(rows),
        bytes_billed=job.total_bytes_billed or 0,
        truncated=bool(truncated_reason),
        truncated_reason=truncated_reason,
        row_hard_limit=ROW_HARD_LIMIT,
    )


def get_schema(table: str, *, project: str, location: str) -> list[dict]:
    """Return INFORMATION_SCHEMA-style column info for a fully-qualified table."""
    client = bigquery.Client(project=project, location=location)
    tbl = client.get_table(table)
    return [
        {"name": f.name, "type": f.field_type, "mode": f.mode, "description": f.description or ""}
        for f in tbl.schema
    ]
