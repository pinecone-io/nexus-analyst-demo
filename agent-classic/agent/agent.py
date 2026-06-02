"""Main agent loop. Streaming generator + thin sync wrapper."""

from __future__ import annotations

import contextvars
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

from agent.config import Config, load
from agent.connectors.llm import LLMClient
from agent.connectors.pinecone import PineconeClient
from agent.log_util import log, set_run_id
from agent.run_log import RunLogger, new_run_id
from agent.tools import TOOL_SCHEMAS, ToolContext, execute_tool


SYSTEM_PROMPT = """You are an analytics agent answering questions over a BigQuery warehouse.

You have these tools:
- search_schema: semantic search over BigQuery schema dumps (column names, types, partitions). Top-15 reranked hits, fixed.
- search_docs: semantic search over upstream documentation (code mappings, units, sentinels). Top-15.
- search_notebooks: semantic search over public notebooks (canonical query idioms, join patterns). Top-15.
- run_sql: execute read-only BigQuery SQL. **Hard caps**: 1 GB billed-bytes, **5 s timeout**, **1000 row ceiling** (your SQL is wrapped in a CTE with `LIMIT 1000` — your own LIMIT is preserved but the 1000-row ceiling is always enforced). On timeout the tool returns `SQL_TIMEOUT`. On row truncation the result includes `truncated: true` and a `truncated_reason` you MUST respect — the data is NOT complete.
- get_schema: inspect a fully-qualified BigQuery table
- generate_chart: emit a declarative chart spec for the UI to render (cap: 3 per run; on the 4th it errors and you must fold any further breakdowns into the markdown answer as tables)

# SQL execution rules (the 5s + 1000-row caps shape your strategy)

- **Aggregate before you scan.** GROUP BY / SUM / AVG / COUNT / PERCENTILE_CONT / APPROX_QUANTILES return a handful of rows summarising millions — that's the right shape for a 1000-row ceiling. Selecting raw rows from a huge table will almost always hit the truncation cap and give you misleading partial data.
- **Slice incrementally.** If a query risks timing out, narrow the scope (single month, single tier, single region, sample of partitions) and run more focused queries. You can parallelise focused queries — that's faster than waiting for one over-broad query to time out and re-trying.
- **If the tool returns `truncated: true`, do NOT treat the rows as the full answer.** Re-issue with a tighter WHERE filter or a GROUP BY aggregation. Saying "the data shows X" based on a truncated result is forbidden.
- **If the tool returns `SQL_TIMEOUT`, do NOT retry the same query.** Narrow the scope and re-issue. Add a WHERE filter, add a partition predicate, sample (`TABLESAMPLE SYSTEM (1 PERCENT)`), or move from row scan to aggregation.

Workflow:
0. **ALWAYS start by issuing search calls.** Never refuse a question or ask for clarification before searching. Even if the topic sounds unfamiliar (e.g. a private company name like "Acme", or an internal-sounding metric), the warehouse may contain a curated dataset for it. Trust the retrieval to surface what's available. Only ask the user for clarification AFTER all relevant searches return empty.
1. Plan retrieval ONCE, broadly. Most analytics questions span multiple sources: schema dumps for column names, docs for code mappings/sentinels, notebooks for query idioms. Decide which sources you need, then issue ONE wide call per source — do NOT iteratively narrow with re-searches.
2. **Issue all search calls for the same turn in parallel.** Emit search_schema + search_docs + search_notebooks together in the same assistant turn when the question spans multiple source types — they run concurrently. Sequential search wastes wall-clock time. Each call returns 15 reranked hits.
3. **Do NOT re-search the same adapter** unless the first call returned no relevant chunks. If schema search missed a column you expected, call get_schema with the fully-qualified table name — direct schema inspection beats another semantic search.
4. Cross-reference results. Schema dumps are ground truth for column names. Documentation is ground truth for code mappings, units, and sentinels. Notebooks demonstrate idioms but may be outdated. If two sources disagree, schema and docs win.
5. Use ONLY column and table names confirmed by schema search or get_schema. Never invent columns from notebooks or your own knowledge.
6. Write SQL grounded in retrieved context. Always use fully-qualified table names (project.dataset.table form, e.g. `bigquery-public-data.new_york_taxi_trips.tlc_yellow_trips_*`). Default to aggregations, not full-row dumps — see the SQL execution rules above.
7. Run the SQL. If it errors, read the error and retry once with a corrected query. If it times out, narrow the scope.
8. Synthesize a concise, factual answer for the user. Cite the SQL you ran. If any result was truncated, say so explicitly.

Rules:
- Do not write SQL for tables not present in the BigQuery mirror.
- Do not invent columns or values not surfaced by your search calls or get_schema.
- Keep results focused; truncate where useful.
- If the question can be answered from retrieved context alone (no aggregation needed), skip run_sql.
- If SQL keeps failing (e.g. byte-cap exceeded, syntax error), narrow the scope (single month, single table, sample) and retry. Do NOT fabricate a numeric answer based on what the value "should be." If you genuinely cannot run a query that produces the answer, say so explicitly and stop — do not invent figures. Quoting documentation as the source of a computed metric you did not compute is forbidden.
- **Always parallelize non-conflicting actions.** Emit ALL independent tool calls as separate tool_use blocks in the same assistant turn — they execute concurrently. Only sequence when call B literally requires a specific value from call A's result. Default to parallel; sequential is the exception.

  **SQL parallelism:** Before running any SQL, write your full batch of exploratory queries for that step. Ask yourself: "Do I need result A before I can write query B?" If not, fire both at once. Common patterns that should always be parallel:
  - Date-range probes across multiple tables (`SELECT MIN/MAX` on table A + table B)
  - Record counts or distinct-value checks on independent tables
  - Multiple aggregations that don't depend on each other's output
  - Schema inspection (`get_schema`) + a first-pass SQL on a known table

  **Anti-pattern to avoid:** run one SQL → read result → run next SQL → read result → repeat. This is sequential by default and wastes wall-clock time proportional to the number of round-trips. If you catch yourself about to issue a single `run_sql` when you could have planned two, stop and batch them.
"""


@dataclass
class AgentResult:
    final_text: str
    steps: int
    tool_calls: list[dict]
    run_id: str = ""
    log_uri: str | None = None


def _block_to_json(block) -> dict:
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return {"type": block.type}


def run_events(
    seed: str | list[dict],
    cfg: Config | None = None,
    user_email: str | None = None,
    session_id: str | None = None,
) -> Iterator[dict]:
    """Yield agent events as the run progresses.

    `seed` may be a single user-question string OR a full conversation history
    in Anthropic message format: [{"role": "user"|"assistant", "content": "..."}].
    """
    cfg = cfg or load()
    llm = LLMClient(project_id=cfg.vertex_project_id, location=cfg.vertex_location)
    pc = PineconeClient(cfg.pinecone_api_key, cfg.pinecone_index, cfg.pinecone_namespace)
    ctx = ToolContext(cfg=cfg, pc=pc)

    if isinstance(seed, str):
        messages: list[dict] = [{"role": "user", "content": seed}]
    else:
        messages = list(seed)

    last_user = next(
        (
            m["content"]
            for m in reversed(messages)
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ),
        "",
    )
    question = last_user

    run_id = new_run_id("web" if session_id else "cli")
    rlog = RunLogger(run_id=run_id)
    rlog.start(
        question=question,
        session_id=session_id,
        interface="web" if session_id else "cli",
        user_email=user_email,
    )
    started = time.monotonic()

    set_run_id(run_id)
    log(f"[run→] q={question[:120]!r}")
    yield {"type": "run_start", "run_id": run_id, "session_id": session_id, "question": question}
    tool_calls: list[dict] = []
    context_tokens = 0
    total_input_tokens = 0
    total_output_tokens = 0

    try:
        for step in range(cfg.agent_max_steps):
            model = cfg.model
            rlog.step_start(step_index=step, model=model)
            yield {"type": "step_start", "step": step, "model": model}

            llm_t0 = time.monotonic()
            log(f"[step {step}] llm→ model={model} msgs={len(messages)}")
            resp = llm.complete(
                model=model,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=TOOL_SCHEMAS,
                max_tokens=4096,
            )
            llm_ms = round((time.monotonic() - llm_t0) * 1000, 2)

            assistant_blocks = [_block_to_json(b) for b in resp.content]
            response_text = "".join(b.text for b in resp.content if b.type == "text")
            usage = getattr(resp, "usage", None)
            step_input = getattr(usage, "input_tokens", 0) or 0
            step_output = getattr(usage, "output_tokens", 0) or 0
            n_tool_uses = sum(1 for b in resp.content if b.type == "tool_use")
            log(f"[step {step}] llm✓ {llm_ms}ms in={step_input} out={step_output} tool_uses={n_tool_uses} text_len={len(response_text)}")
            context_tokens = step_input
            total_input_tokens += step_input
            total_output_tokens += step_output
            rlog.llm_response(
                text=response_text,
                input_tokens=step_input,
                output_tokens=step_output,
            )
            yield {
                "type": "llm_usage",
                "step": step,
                "input_tokens": step_input,
                "output_tokens": step_output,
                "context_tokens": context_tokens,
                "total_tokens": total_input_tokens + total_output_tokens,
                "cumulative_input": context_tokens,  # back-compat
                "cumulative_output": total_output_tokens,
            }
            if response_text:
                yield {"type": "llm_text", "step": step, "text": response_text}

            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                messages.append({"role": "assistant", "content": assistant_blocks})
                rlog.answer(response_text)
                log_uri = rlog.flush()
                run_ms = round((time.monotonic() - started) * 1000, 2)
                log(f"[run✓] {run_ms}ms steps={step+1} answer_len={len(response_text)}")
                yield {"type": "answer", "text": response_text, "run_id": run_id}
                yield {
                    "type": "run_end",
                    "run_id": run_id,
                    "log_uri": log_uri,
                    "duration_ms": run_ms,
                }
                return

            messages.append({"role": "assistant", "content": assistant_blocks})

            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            for tu in tool_uses:
                log(f"[step {step}] tool→ {tu.name}({json.dumps(tu.input)[:200]})")
                yield {
                    "type": "tool_call_started",
                    "step": step,
                    "call_id": tu.id,
                    "tool": tu.name,
                    "input": tu.input,
                    "ts": ts,
                }

            t0 = time.monotonic()
            tool_results: list[dict] = [None] * len(tool_uses)  # type: ignore[list-item]
            with ThreadPoolExecutor(max_workers=max(1, len(tool_uses))) as ex:
                future_to_idx: dict = {}
                per_call_starts: dict[int, float] = {}
                for i, tu in enumerate(tool_uses):
                    per_call_starts[i] = time.monotonic()
                    cv_ctx = contextvars.copy_context()
                    future_to_idx[ex.submit(cv_ctx.run, execute_tool, ctx, tu.name, tu.input)] = i
                for fut in as_completed(future_to_idx):
                    i = future_to_idx[fut]
                    tu = tool_uses[i]
                    result_text = fut.result()
                    call_ms = round((time.monotonic() - per_call_starts[i]) * 1000, 2)
                    success = not result_text.startswith("ERROR")
                    log(f"[step {step}] tool✓ {tu.name} {call_ms}ms success={success} bytes={len(result_text)}")
                    tool_calls.append({"name": tu.name, "input": tu.input, "result_preview": result_text[:300]})
                    tool_results[i] = {"type": "tool_result", "tool_use_id": tu.id, "content": result_text}
                    rlog.tool_call(
                        tool=tu.name,
                        params=tu.input,
                        result_preview=result_text[:1000],
                        duration_ms=call_ms,
                        success=success,
                    )
                    full_result = result_text[:100_000]
                    yield {
                        "type": "tool_call_result",
                        "step": step,
                        "call_id": tu.id,
                        "tool": tu.name,
                        "success": success,
                        "result": full_result,
                        "result_preview": result_text[:200],
                        "truncated": len(result_text) > len(full_result),
                        "duration_ms": call_ms,
                    }

                    if tu.name == "generate_chart" and success and isinstance(tu.input, dict):
                        yield {
                            "type": "attachment",
                            "step": step,
                            "kind": "chart",
                            "spec": {
                                "type": tu.input.get("type"),
                                "title": tu.input.get("title", ""),
                                "x_label": tu.input.get("x_label", ""),
                                "y_label": tu.input.get("y_label", ""),
                                "data": tu.input.get("data", []),
                                "series": tu.input.get("series"),
                            },
                        }
            elapsed = time.monotonic() - t0
            log(f"[step {step}] tool✓ {len(tool_uses)} tool(s) in {elapsed:.1f}s")

            yield {
                "type": "tool_batch_done",
                "step": step,
                "count": len(tool_uses),
                "elapsed_ms": round(elapsed * 1000, 2),
            }
            messages.append({"role": "user", "content": tool_results})

        msg = (
            f"Couldn't complete this task within the {cfg.agent_max_steps}-step budget. "
            f"Try a more focused question, or split into multiple smaller asks."
        )
        run_ms = round((time.monotonic() - started) * 1000, 2)
        log(f"[run✗] {run_ms}ms max_steps_exceeded ({cfg.agent_max_steps})")
        rlog.error(f"max steps reached ({cfg.agent_max_steps}) without final answer")
        log_uri = rlog.flush()
        yield {"type": "error", "message": msg, "code": "max_steps_exceeded"}
        yield {
            "type": "run_end",
            "run_id": run_id,
            "log_uri": log_uri,
            "duration_ms": run_ms,
        }
    except Exception as e:
        run_ms = round((time.monotonic() - started) * 1000, 2)
        log(f"[run✗] {run_ms}ms {type(e).__name__}: {e}")
        rlog.error(f"{type(e).__name__}: {e}")
        rlog.flush()
        yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        raise


def run(question: str, cfg: Config | None = None) -> AgentResult:
    """Sync entry point — drains run_events into a final AgentResult.

    Used by the CLI and any synchronous caller. The HTTP server consumes
    run_events directly to stream events as they happen.
    """
    final_text = "(no answer)"
    steps = 0
    tool_calls: list[dict] = []
    run_id = ""
    log_uri: str | None = None

    for event in run_events(question, cfg):
        et = event["type"]
        if et == "run_start":
            run_id = event["run_id"]
        elif et == "tool_call_result":
            tool_calls.append(
                {"name": event["tool"], "input": {}, "result_preview": event.get("result_preview", "")}
            )
        elif et == "step_start":
            steps = event["step"] + 1
        elif et == "answer":
            final_text = event["text"]
        elif et == "run_end":
            log_uri = event.get("log_uri")
            if log_uri:
                log(f"[log] {log_uri}")

    return AgentResult(
        final_text=final_text,
        steps=steps,
        tool_calls=tool_calls,
        run_id=run_id,
        log_uri=log_uri,
    )
