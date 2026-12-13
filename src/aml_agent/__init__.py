"""aml-agent: investigate an alert up to a human review, then review it.

uv run aml-agent investigate data/alerts/ALERT-0001.txt   # runs, then pauses; prints the thread ID
uv run aml-agent review ALERT-0001-20261213-101500        # approve or override, then it finishes
uv run aml-agent pending                                  # every investigation waiting for review
uv run aml-agent history ALERT-0001-20261213-101500       # one investigation's audit trail
"""

import argparse
import datetime as dt
import json
import sys
import time
from itertools import pairwise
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
    thread_id = f"{alert_path.stem}-{dt.datetime.now(dt.UTC):%Y%m%d-%H%M%S}"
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


def utc(timestamp: str) -> str:
    """'2026-12-13T13:01:41.18+00:00' -> '2026-12-13 13:01:41 UTC'."""
    return f"{dt.datetime.fromisoformat(timestamp):%Y-%m-%d %H:%M:%S} UTC"


def waited(since: str, now: dt.datetime) -> str:
    """How long ago, roughly: '45m', '3h 05m', '2d 4h'."""
    minutes = int((now - dt.datetime.fromisoformat(since)).total_seconds() // 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours}h"
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def pending(graph: CompiledStateGraph, now: dt.datetime) -> None:
    """One line per investigation paused for review, longest waiting first."""
    thread_ids = dict.fromkeys(
        c.config["configurable"]["thread_id"] for c in graph.checkpointer.list(None)
    )
    paused = []
    for thread_id in thread_ids:
        state = graph.get_state(thread(thread_id))
        # Paused means waiting at the review now; a finished run has nothing next.
        if state.next == ("review",) and state.interrupts:
            proposed = state.interrupts[0].value["disposition"]
            alert_id = state.values["triage"].alert_id
            paused.append((state.created_at, thread_id, alert_id, proposed))
    if not paused:
        print("No investigation is waiting for review.")
    for since, thread_id, alert_id, proposed in sorted(paused):
        print(f"{thread_id}  {alert_id}  {proposed:<13}  waiting {waited(since, now)}")


def history(graph: CompiledStateGraph, thread_id: str) -> None:
    """The audit trail, oldest first: the steps that ran, the human reviews, the outcome."""
    # Oldest first. Each snapshot names the step about to run; the next one is saved when it ends.
    snapshots = list(reversed(list(graph.get_state_history(thread(thread_id)))))
    if not snapshots:
        sys.exit(f"No investigation {thread_id!r} in {CHECKPOINTS}")
    values = snapshots[-1].values
    print(f"{thread_id} · {values['triage'].alert_id}\n\nSteps")
    for before, after in pairwise(snapshots):
        for step in before.next:
            if step != "__start__":
                print(f"  {utc(after.created_at)}  {step}")
    print("\nReviews")
    for r in values.get("reviews", []):
        reason = f": {r['reason']}" if r["reason"] else ""
        print(f"  {utc(r['at'])}  {r['action']} (proposed {r['proposed']}){reason}")
    if not values.get("reviews"):
        print("  none yet")
    final = values.get("final_disposition")
    print(f"\nFinal: {final}" if final else f"\nWaiting for review: {values['disposition']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="aml-agent", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("investigate", help="run on an alert until the review").add_argument(
        "alert", type=Path
    )
    commands.add_parser("review", help="review a paused investigation").add_argument("thread_id")
    commands.add_parser("pending", help="list the investigations waiting for review")
    commands.add_parser("history", help="print one investigation's audit trail").add_argument(
        "thread_id"
    )
    args = parser.parse_args()

    settings = Settings()
    graph = build_investigation_graph(
        get_chat_model(settings), build_tools(connect()), open_checkpointer(CHECKPOINTS)
    )
    if args.command == "investigate":
        investigate(graph, args.alert)
    elif args.command == "review":
        review(graph, args.thread_id)
    elif args.command == "pending":
        pending(graph, dt.datetime.now(dt.UTC))
    else:
        history(graph, args.thread_id)
