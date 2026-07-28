"""Main agent loop. Streaming generator + thin sync wrapper."""

from __future__ import annotations

import contextvars
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

from agent.config import Config, load
from agent.connectors.llm import LLMClient
from agent.connectors.nexus import NexusClient
from agent.log_util import log, set_run_id
from agent.run_log import RunLogger, new_run_id
from agent.tools import TOOL_SCHEMAS, ToolContext, execute_tool


SYSTEM_PROMPT = (Path(__file__).parent / "system.txt").read_text()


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
    # Minted here (not at its old spot below) so it exists before ToolContext:
    # reused as-is for comparison_group, since it's already exactly the "one
    # id per user turn, distinct across turns" the Nexus API wants.
    run_id = new_run_id("web" if session_id else "cli")
    llm = LLMClient(project_id=cfg.vertex_project_id, location=cfg.vertex_location)
    nexus = NexusClient(cfg.nexus_api_url, cfg.nexus_api_key, cfg.nexus_context_id)
    ctx = ToolContext(cfg=cfg, nexus=nexus, comparison_group=run_id)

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
                    # Copy contextvars (run_id) so threaded tool execution carries the trace.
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
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
        }
    except Exception as e:
        run_ms = round((time.monotonic() - started) * 1000, 2)
        log(f"[run✗] {run_ms}ms {type(e).__name__}: {e}")
        rlog.error(f"{type(e).__name__}: {e}")
        rlog.flush()
        yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        raise
    finally:
        nexus.close()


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
