"""aml-agent: investigate an alert up to a human review, then review it.

uv run aml-agent investigate data/alerts/ALERT-0001.txt   # runs, then pauses; prints the thread ID
uv run aml-agent review ALERT-0001-20261213-101500        # approve or override, then it finishes
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import ValidationError

from aml_agent.bank.db import connect
from aml_agent.bank.tools import build_tools
from aml_agent.config import Settings
from aml_agent.evidence import WORKFLOW
from aml_agent.investigation import (
    ReviewAnswer,
    build_investigation_graph,
    open_checkpointer,
    thread,
)
from aml_agent.llm import get_chat_model

CHECKPOINTS = Path("data/checkpoints.db")


def print_trace(messages: list[AnyMessage]) -> None:
    """Show each tool call the agent made."""
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            by = " (workflow)" if message.name == WORKFLOW else ""
            for call in message.tool_calls:
                print(f"  → {call['name']}({call['args']}){by}", file=sys.stderr)
        elif isinstance(message, ToolMessage):
            print(f"    ← {len(message.content)} chars", file=sys.stderr)


def show_pause(graph: CompiledStateGraph, thread_id: str) -> bool:
    """Print what waits for review. False if the investigation is not paused."""
    state = graph.get_state(thread(thread_id))
    if not state.interrupts:
        return False
    pause = state.interrupts[0].value
    print(f"\n{'=' * 80}\nREVIEW {thread_id} · proposed: {pause['disposition']}\n")
    print(json.dumps(pause["recommendation"], indent=2, ensure_ascii=False))
    if pause["draft"]:
        print("\nDraft SAR narrative:\n\n" + pause["draft"])
    return True


def ask() -> ReviewAnswer:
    while True:
        action = input("\napprove or override? ").strip().lower()
        reason = input("reason: ").strip() if action == "override" else ""
        try:
            return ReviewAnswer(action=action, reason=reason)
        except ValidationError as exc:
            print(f"  {exc.errors()[0]['msg']}")


def investigate(graph: CompiledStateGraph, alert_path: Path) -> None:
    thread_id = f"{alert_path.stem}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    started = time.perf_counter()
    state = graph.invoke({"alert_text": alert_path.read_text()}, thread(thread_id))
    print("Evidence gathering:", file=sys.stderr)
    print_trace(state["evidence"])
    print("\n" + state["summary"])
    show_pause(graph, thread_id)
    print(
        f"\n[{time.perf_counter() - started:.1f}s] Paused for review: "
        f"uv run aml-agent review {thread_id}",
        file=sys.stderr,
    )


def review(graph: CompiledStateGraph, thread_id: str) -> None:
    if not graph.get_state(thread(thread_id)).values:
        sys.exit(f"No investigation {thread_id!r} in {CHECKPOINTS}")
    # An override to SAR writes a draft and pauses again, so keep asking until it is final.
    while show_pause(graph, thread_id):
        graph.invoke(Command(resume=ask().model_dump()), thread(thread_id))
    state = graph.get_state(thread(thread_id)).values
    print(f"\nFinal: {state['final_disposition']}")
    for r in state["reviews"]:
        reason = f": {r['reason']}" if r["reason"] else ""
        print(f"  {r['at']} {r['action']} (proposed {r['proposed']}){reason}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="aml-agent", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("investigate", help="run on an alert until the review").add_argument(
        "alert", type=Path
    )
    commands.add_parser("review", help="review a paused investigation").add_argument("thread_id")
    args = parser.parse_args()

    settings = Settings()
    graph = build_investigation_graph(
        get_chat_model(settings), build_tools(connect()), open_checkpointer(CHECKPOINTS)
    )
    if args.command == "investigate":
        investigate(graph, args.alert)
    else:
        review(graph, args.thread_id)
