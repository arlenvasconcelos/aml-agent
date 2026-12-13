"""Phase 1: run the agent on a case and record everything the graders need as a plain dict."""

import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from aml_agent.draft import draft_report
from aml_agent.evals.dataset import Case
from aml_agent.evidence import MAX_TOOL_ROUNDS, WORKFLOW, gather_evidence
from aml_agent.recommend import recommend
from aml_agent.triage import triage_alert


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
    case: Case, run: int, model: str, llm: BaseChatModel, graph: CompiledStateGraph
) -> dict[str, Any]:
    """Run every step on one alert and return the run as a JSON-ready record."""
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
    }
    started = time.perf_counter()
    try:
        triage = triage_alert(case.alert_text, llm)
        record["triage"] = triage.model_dump(mode="json")
        messages = gather_evidence(graph, triage)
        record["tool_rounds"] = sum(
            1 for m in messages if isinstance(m, AIMessage) and m.tool_calls and m.name != WORKFLOW
        )
        record["tool_calls"] = tool_calls(messages)
        record["summary"] = messages[-1].text
        recommendation = recommend(triage, record["summary"], llm)
        record["recommendation"] = recommendation.model_dump()
        if recommendation.disposition == "recommend_sar":
            draft = draft_report(triage.alert_id, triage.customer_id, recommendation, llm)
            record["draft"] = draft.model_dump()
    # Broad on purpose: a timeout or a malformed model reply is a failed run to grade,
    # not a reason to abort the remaining runs.
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["seconds"] = round(time.perf_counter() - started, 1)
    return record
