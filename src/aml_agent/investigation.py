"""The whole investigation as one graph, which pauses for a human review before anything is final.

triage → evidence → recommend → [draft, for a SAR] → review ⏸ → done
An override to SAR goes back through draft and review, so the analyst sees the new draft.
"""

import datetime as dt
import operator
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, model_validator
from typing_extensions import TypedDict

from aml_agent.draft import SarDraft, draft_report
from aml_agent.evidence import build_evidence_graph, gather_evidence
from aml_agent.recommend import Recommendation, recommend
from aml_agent.schemas import AlertTriage
from aml_agent.triage import triage_alert

Disposition = Literal["recommend_sar", "close"]


class ReviewAnswer(BaseModel):
    """The analyst's answer: approve the disposition, or override it with a reason."""

    action: Literal["approve", "override"]
    reason: str = ""

    @model_validator(mode="after")
    def override_needs_a_reason(self) -> "ReviewAnswer":
        if self.action == "override" and not self.reason.strip():
            raise ValueError("an override needs a reason")
        return self


class InvestigationState(TypedDict, total=False):
    alert_text: str
    triage: AlertTriage
    evidence: list[AnyMessage]
    summary: str
    recommendation: Recommendation
    # The disposition on the table: the agent's, until an analyst overrides it.
    disposition: Disposition
    draft: SarDraft | None
    # The audit trail of human decisions. operator.add appends each review instead of replacing.
    reviews: Annotated[list[dict[str, Any]], operator.add]
    # Set only by a human: approving, or overriding to close.
    final_disposition: Disposition


def build_investigation_graph(
    llm: BaseChatModel, tools: Sequence[BaseTool], checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    evidence_graph = build_evidence_graph(llm, tools)

    def triage(state: InvestigationState) -> dict:
        return {"triage": triage_alert(state["alert_text"], llm)}

    def evidence(state: InvestigationState) -> dict:
        messages = gather_evidence(evidence_graph, state["triage"])
        return {"evidence": messages, "summary": messages[-1].text}

    def recommendation(state: InvestigationState) -> dict:
        result = recommend(state["triage"], state["summary"], llm)
        return {"recommendation": result, "disposition": result.disposition}

    def draft(state: InvestigationState) -> dict:
        t = state["triage"]
        return {"draft": draft_report(t.alert_id, t.customer_id, state["recommendation"], llm)}

    def review(state: InvestigationState) -> dict:
        # On resume this node runs again from the top, and interrupt() returns the analyst's
        # answer instead of pausing. So nothing before it may have side effects.
        draft = state.get("draft")
        answer = ReviewAnswer.model_validate(
            interrupt(
                {
                    "disposition": state["disposition"],
                    "recommendation": state["recommendation"].model_dump(),
                    "draft": draft.to_text() if draft else None,
                }
            )
        )
        entry = {
            "proposed": state["disposition"],
            **answer.model_dump(),
            "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        if answer.action == "approve":
            return {"reviews": [entry], "final_disposition": state["disposition"]}
        if state["disposition"] == "recommend_sar":
            return {
                "reviews": [entry],
                "disposition": "close",
                "draft": None,
                "final_disposition": "close",
            }
        return {"reviews": [entry], "disposition": "recommend_sar"}

    graph = StateGraph(InvestigationState)
    graph.add_node("triage", triage)
    graph.add_node("evidence", evidence)
    graph.add_node("recommend", recommendation)
    graph.add_node("draft", draft)
    graph.add_node("review", review)
    graph.add_edge(START, "triage")
    graph.add_edge("triage", "evidence")
    graph.add_edge("evidence", "recommend")
    graph.add_conditional_edges(
        "recommend", lambda s: "draft" if s["disposition"] == "recommend_sar" else "review"
    )
    graph.add_edge("draft", "review")
    graph.add_conditional_edges("review", lambda s: END if s.get("final_disposition") else "draft")
    return graph.compile(checkpointer=checkpointer, name="investigation")


def thread(thread_id: str) -> dict:
    """The config that names one saved investigation, to start it or to resume it.

    The same ID is the Langfuse session, so the first run and every review resume are grouped.
    """
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {"langfuse_session_id": thread_id},
    }


def strict_serializer() -> JsonPlusSerializer:
    """Loading a checkpoint rebuilds only messages, built-in types and our three state models.

    Anything else in saved state is refused, so editing a checkpoint can't make Python build
    arbitrary objects. LangGraph's permissive default only warns.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=None).with_msgpack_allowlist(
        [AlertTriage, Recommendation, SarDraft]
    )


def open_checkpointer(path: Path) -> SqliteSaver:
    """Saved investigations in a SQLite file, so a paused one survives the program exiting."""
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=strict_serializer())
