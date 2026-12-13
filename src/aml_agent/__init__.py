import sys
import time
from pathlib import Path

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from aml_agent.bank.db import connect
from aml_agent.bank.tools import build_tools
from aml_agent.config import Settings
from aml_agent.draft import draft_report
from aml_agent.evidence import WORKFLOW, build_evidence_graph, gather_evidence
from aml_agent.llm import get_chat_model
from aml_agent.recommend import recommend
from aml_agent.triage import triage_alert


def print_trace(messages: list[AnyMessage]) -> None:
    """Show each tool call the agent made."""
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            by = " (workflow)" if message.name == WORKFLOW else ""
            for call in message.tool_calls:
                print(f"  → {call['name']}({call['args']}){by}", file=sys.stderr)
        elif isinstance(message, ToolMessage):
            print(f"    ← {len(message.content)} chars", file=sys.stderr)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: aml-agent <path-to-alert.txt>")

    settings = Settings()
    llm = get_chat_model(settings)
    alert_text = Path(sys.argv[1]).read_text()

    started = time.perf_counter()
    triage = triage_alert(alert_text, llm)
    print(triage.model_dump_json(indent=2))

    graph = build_evidence_graph(llm, build_tools(connect()))
    print("\nGathering evidence:", file=sys.stderr)
    messages = gather_evidence(graph, triage)
    print_trace(messages)
    summary = messages[-1].text
    print("\n" + summary)

    print("\nRecommendation:")
    recommendation = recommend(triage, summary, llm)
    print(recommendation.model_dump_json(indent=2))
    if recommendation.disposition == "recommend_sar":
        draft = draft_report(triage.alert_id, triage.customer_id, recommendation, llm)
        print("\nDraft SAR narrative:\n\n" + draft.to_text())

    print(f"\n[{settings.llm_model} · {time.perf_counter() - started:.1f}s]", file=sys.stderr)
