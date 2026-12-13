import datetime as dt
import re

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from aml_agent import history, investigation, pending, waited
from aml_agent.draft import SarDraft
from aml_agent.investigation import (
    ReviewAnswer,
    build_investigation_graph,
    open_checkpointer,
    thread,
)
from aml_agent.recommend import Recommendation
from aml_agent.schemas import AlertTriage
from tests.test_schemas import VALID

DRAFT = SarDraft(subject="s", activity="a", red_flags="r", conclusion="c")
NOW = dt.datetime.now(dt.UTC)


@pytest.fixture
def agent_recommends(monkeypatch):
    """Replace every model step with a fixed answer; returns a setter for the disposition."""
    calls = {"draft": 0}

    def fake_draft(*args):
        calls["draft"] += 1
        return DRAFT

    def set_disposition(disposition):
        recommendation = Recommendation(
            cited_evidence=[{"fact": "f", "source": "alert"}],
            rationale="r",
            disposition=disposition,
            confidence="high",
        )
        monkeypatch.setattr(investigation, "recommend", lambda *args: recommendation)
        return calls

    monkeypatch.setattr(investigation, "build_evidence_graph", lambda *args: None)
    monkeypatch.setattr(
        investigation, "triage_alert", lambda *args: AlertTriage.model_validate(VALID)
    )
    monkeypatch.setattr(investigation, "gather_evidence", lambda *args: [AIMessage("summary")])
    monkeypatch.setattr(investigation, "draft_report", fake_draft)
    return set_disposition


def start(checkpointer=None, thread_id="t1"):
    graph = build_investigation_graph(None, [], checkpointer or InMemorySaver())
    graph.invoke({"alert_text": "alert"}, thread(thread_id))
    return graph


def resume(graph, thread_id="t1", **answer):
    return graph.invoke(Command(resume=answer), thread(thread_id))


def test_a_sar_pauses_for_review_with_its_draft_and_nothing_final(agent_recommends):
    agent_recommends("recommend_sar")
    graph = start()
    state = graph.get_state(thread("t1"))
    assert state.next == ("review",)
    assert state.interrupts[0].value["draft"] == DRAFT.to_text()
    assert "final_disposition" not in state.values


def test_approving_makes_the_agents_disposition_final(agent_recommends):
    agent_recommends("recommend_sar")
    result = resume(start(), action="approve")
    assert result["final_disposition"] == "recommend_sar"
    assert [r["action"] for r in result["reviews"]] == ["approve"]


def test_overriding_a_sar_closes_it_drops_the_draft_and_keeps_the_reason(agent_recommends):
    agent_recommends("recommend_sar")
    result = resume(start(), action="override", reason="Car sale, documented.")
    assert result["final_disposition"] == "close"
    assert result["draft"] is None
    assert result["reviews"][0] | {"at": None} == {
        "proposed": "recommend_sar",
        "action": "override",
        "reason": "Car sale, documented.",
        "at": None,
    }


def test_overriding_a_close_writes_a_draft_and_asks_again(agent_recommends):
    calls = agent_recommends("close")
    graph = start()
    assert calls["draft"] == 0

    resume(graph, action="override", reason="Funds went to a shell company.")
    state = graph.get_state(thread("t1"))
    assert calls["draft"] == 1
    assert state.next == ("review",)
    assert state.interrupts[0].value["disposition"] == "recommend_sar"

    result = resume(graph, action="approve")
    assert result["final_disposition"] == "recommend_sar"
    assert [r["action"] for r in result["reviews"]] == ["override", "approve"]


def test_a_paused_investigation_survives_a_restart(agent_recommends, tmp_path):
    agent_recommends("recommend_sar")
    path = tmp_path / "checkpoints.db"
    start(open_checkpointer(path), thread_id="ALERT-0001-x")
    # A new process: new graph, new connection, same file.
    graph = build_investigation_graph(None, [], open_checkpointer(path))
    result = resume(graph, thread_id="ALERT-0001-x", action="approve")
    assert result["final_disposition"] == "recommend_sar"
    assert result["triage"] == AlertTriage.model_validate(VALID)
    assert result["draft"] == DRAFT


def test_an_override_needs_a_reason():
    with pytest.raises(ValidationError):
        ReviewAnswer(action="override", reason="  ")
    assert ReviewAnswer(action="approve").reason == ""


def test_pending_lists_paused_investigations_only(agent_recommends, capsys):
    agent_recommends("recommend_sar")
    saver = InMemorySaver()
    start(saver, thread_id="paused")
    resume(start(saver, thread_id="finished"), thread_id="finished", action="approve")
    graph = build_investigation_graph(None, [], saver)

    pending(graph, dt.datetime.now(dt.UTC) + dt.timedelta(hours=3, minutes=5))
    assert capsys.readouterr().out == "paused  ALERT-0001  recommend_sar  waiting 3h 05m\n"


def test_history_shows_steps_then_reviews_then_the_final_decision(agent_recommends, capsys):
    agent_recommends("close")
    graph = start()
    history(graph, "t1", NOW)
    assert capsys.readouterr().out.endswith("Reviews\n  none yet\n\nWaiting for review: close\n")

    resume(graph, action="override", reason="Funds went to a shell company.")
    resume(graph, action="approve")
    history(graph, "t1", NOW)
    out = capsys.readouterr().out
    assert re.findall(r"UTC  (\w+)\n", out.split("Reviews")[0]) == [
        "triage",
        "evidence",
        "recommend",
        "review",
        "draft",
        "review",
    ]
    reviews = re.findall(r"UTC  (.+)\n", out.split("Reviews")[1])
    assert reviews == [
        "override (proposed close): Funds went to a shell company.",
        "approve (proposed recommend_sar)",
    ]
    assert out.endswith("\nFinal: recommend_sar\n")


def test_waited_rounds_to_minutes_hours_or_days():
    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.UTC)
    assert waited("2026-12-13T11:15:30+00:00", now) == "44m"
    assert waited("2026-12-13T08:55:00+00:00", now) == "3h 05m"
    assert waited("2026-12-11T08:00:00+00:00", now) == "2d 4h"


def fail_at(monkeypatch, step, saver=None):
    """Make one model step time out, then start a run that stops there."""

    def timeout(*args):
        raise TimeoutError("model timed out")

    monkeypatch.setattr(investigation, step, timeout)
    saver = saver or InMemorySaver()
    with pytest.raises(TimeoutError):
        start(saver)
    return build_investigation_graph(None, [], saver)


@pytest.mark.parametrize(
    ("step", "alert_id", "stopped_at"),
    [("recommend", "ALERT-0001", "recommend"), ("triage_alert", "-", "triage")],
)
def test_history_shows_where_a_failed_run_stopped(
    agent_recommends, monkeypatch, capsys, step, alert_id, stopped_at
):
    agent_recommends("close")
    history(fail_at(monkeypatch, step), "t1", NOW)
    out = capsys.readouterr().out
    assert out.startswith(f"t1 · {alert_id}\n\nSteps (finished at)\n")
    assert out.endswith(f"\nNot finished: {stopped_at} failed (TimeoutError('model timed out'))\n")


def killed_before_recommend(saver):
    """What a killed process leaves: the run stopped partway, no error saved, no open review."""
    graph = build_investigation_graph(None, [], saver)
    graph.invoke({"alert_text": "alert"}, thread("killed"), interrupt_before=["recommend"])
    return graph


def test_pending_lists_failed_and_killed_runs_apart_from_paused_ones(
    agent_recommends, monkeypatch, capsys
):
    agent_recommends("close")
    saver = InMemorySaver()
    start(saver, thread_id="paused")
    killed_before_recommend(saver)
    graph = fail_at(monkeypatch, "recommend", saver)
    pending(graph, dt.datetime.now(dt.UTC) + dt.timedelta(minutes=50))
    assert capsys.readouterr().out == (
        "paused  ALERT-0001  close          waiting 50m\n"
        "\nNot finished and not waiting for review (failed, killed, or still running):\n"
        "killed  ALERT-0001  stopped at recommend, no error saved, last activity 50m ago\n"
        "t1  ALERT-0001  stopped at recommend, failed, last activity 50m ago\n"
    )


def test_history_doesnt_claim_a_killed_run_is_running(agent_recommends, capsys):
    agent_recommends("close")
    graph = killed_before_recommend(InMemorySaver())
    history(graph, "killed", dt.datetime.now(dt.UTC) + dt.timedelta(hours=2, minutes=10))
    assert capsys.readouterr().out.endswith(
        "\nNot finished: recommend, no error saved, last activity 2h 10m ago. "
        "Killed, or still running.\n"
    )
