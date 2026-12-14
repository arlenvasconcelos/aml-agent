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
from langgraph.types import Command, StateSnapshot
from pydantic import ValidationError

from aml_agent.bank.mcp_client import mcp_tools
from aml_agent.config import Settings
from aml_agent.evidence import WORKFLOW
from aml_agent.investigation import (
    ReviewAnswer,
    build_investigation_graph,
    open_checkpointer,
    thread,
)
from aml_agent.llm import get_chat_model
from aml_agent.tracing import tracing_handler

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


def saved_error(state: StateSnapshot) -> str | None:
    """The error a run stopped on, as saved: "TimeoutError('model timed out')". A killed process
    saves none, so a run with no error may be dead or still going."""
    return next((str(task.error) for task in state.tasks if task.error), None)


def alert_id(state: StateSnapshot) -> str:
    # A run that stopped during triage never learned its alert ID.
    triage = state.values.get("triage")
    return triage.alert_id if triage else "-"


def last_activity(graph: CompiledStateGraph, config: dict | None = None) -> dict[str, str]:
    """When each run last saved anything, by thread ID. The evidence step saves after every tool
    round, so a run still going is never quiet for long."""
    latest: dict[str, str] = {}
    for c in graph.checkpointer.list(config):
        thread_id, ts = c.config["configurable"]["thread_id"], c.checkpoint["ts"]
        if thread_id not in latest or ts > latest[thread_id]:
            latest[thread_id] = ts
    return latest


def is_paused(state: StateSnapshot) -> bool:
    return state.next == ("review",) and bool(state.interrupts)


def pending(graph: CompiledStateGraph, now: dt.datetime) -> None:
    """Runs paused for review, then unfinished runs no one waits on: longest waiting first."""
    paused, unfinished = [], []
    for thread_id, active in last_activity(graph).items():
        state = graph.get_state(thread(thread_id))
        if is_paused(state):
            proposed = state.interrupts[0].value["disposition"]
            paused.append((state.created_at, thread_id, alert_id(state), proposed))
        # A finished run has nothing next.
        elif state.next:
            how = "failed" if saved_error(state) else "no error saved"
            unfinished.append((active, thread_id, alert_id(state), ", ".join(state.next), how))
    if not paused:
        print("No investigation is waiting for review.")
    for since, thread_id, alert, proposed in sorted(paused):
        print(f"{thread_id}  {alert}  {proposed:<13}  waiting {waited(since, now)}")
    if unfinished:
        print("\nNot finished and not waiting for review (failed, killed, or still running):")
    for active, thread_id, alert, step, how in sorted(unfinished):
        print(
            f"{thread_id}  {alert}  stopped at {step}, {how}, "
            f"last activity {waited(active, now)} ago"
        )


def history(graph: CompiledStateGraph, thread_id: str, now: dt.datetime) -> None:
    """The audit trail, oldest first: the steps that ran, the human reviews, the outcome."""
    # Oldest first. Each snapshot names the step about to run; the next one is saved when it ends.
    snapshots = list(reversed(list(graph.get_state_history(thread(thread_id)))))
    if not snapshots:
        sys.exit(f"No investigation {thread_id!r} in {CHECKPOINTS}")
    last = snapshots[-1]
    values = last.values
    print(f"{thread_id} · {alert_id(last)}\n\nSteps (finished at)")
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
    if final := values.get("final_disposition"):
        print(f"\nFinal: {final}")
    elif is_paused(last):
        print(f"\nWaiting for review: {values['disposition']}")
    else:
        step = ", ".join(last.next)
        if error := saved_error(last):
            print(f"\nNot finished: {step} failed ({error})")
        else:
            active = last_activity(graph, thread(thread_id))[thread_id]
            print(
                f"\nNot finished: {step}, no error saved, last activity "
                f"{waited(active, now)} ago. Killed, or still running."
            )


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
        get_chat_model(settings),
        mcp_tools(settings.bank_mcp_url, settings.bank_mcp_token.get_secret_value()),
        open_checkpointer(CHECKPOINTS),
    )
    if handler := tracing_handler(settings):
        graph = graph.with_config(callbacks=[handler])
    if args.command == "investigate":
        investigate(graph, args.alert)
    elif args.command == "review":
        review(graph, args.thread_id)
    elif args.command == "pending":
        pending(graph, dt.datetime.now(dt.UTC))
    else:
        history(graph, args.thread_id, dt.datetime.now(dt.UTC))
