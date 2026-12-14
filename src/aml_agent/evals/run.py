"""Phase 1: run the agent on a case and record everything the graders need as a plain dict."""

import time
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langfuse.langchain import CallbackHandler
from langgraph.graph.state import CompiledStateGraph

from aml_agent.evals.dataset import Case
from aml_agent.evidence import MAX_TOOL_ROUNDS, WORKFLOW
from aml_agent.investigation import thread


def tool_calls(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    """Pair each tool call the model made with the result it got back."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    calls = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results.get(call["id"])
            calls.append(
                {
                    "by": WORKFLOW if message.name == WORKFLOW else "model",
                    "name": call["name"],
                    "args": call["args"],
                    "status": result.status if result else "missing",
                    "output": result.content if result else "",
                }
            )
    return calls


def record_run(
    case: Case,
    run: int,
    model: str,
    graph: CompiledStateGraph,
    session: str,
    tracing: CallbackHandler | None = None,
) -> dict[str, Any]:
    """Run the investigation graph on one alert up to the human review, and record it as JSON.

    The eval stops at the review pause: it grades the agent's work, not an analyst's decision.
    `session` (the runs file's timestamp) keeps each eval's runs in their own Langfuse session.
    """
    record: dict[str, Any] = {
        "alert_id": case.alert_id,
        "run": run,
        "model": model,
        "max_tool_rounds": MAX_TOOL_ROUNDS,
        "triage": None,
        "tool_rounds": 0,
        "tool_calls": [],
        "summary": "",
        "recommendation": None,
        "draft": None,
        "error": None,
        "trace_id": None,
    }
    started = time.perf_counter()
    config = thread(f"{session}-{case.alert_id}-run{run}")
    config["metadata"]["langfuse_tags"] = ["eval"]
    try:
        graph.invoke({"alert_text": case.alert_text}, config)
    # Broad on purpose: a timeout or a malformed model reply is a failed run to grade,
    # not a reason to abort the remaining runs.
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"

    if tracing:
        record["trace_id"] = tracing.last_trace_id

    # The checkpointer kept every step that finished, so a failed run still records its progress.
    state = graph.get_state(config).values
    if "triage" in state:
        record["triage"] = state["triage"].model_dump(mode="json")
    if "evidence" in state:
        messages = state["evidence"]
        record["tool_rounds"] = sum(
            1 for m in messages if isinstance(m, AIMessage) and m.tool_calls and m.name != WORKFLOW
        )
        record["tool_calls"] = tool_calls(messages)
        record["summary"] = state["summary"]
    if "recommendation" in state:
        record["recommendation"] = state["recommendation"].model_dump()
    if state.get("draft"):
        record["draft"] = state["draft"].model_dump()
    record["seconds"] = round(time.perf_counter() - started, 1)
    return record
