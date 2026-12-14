"""aml-eval: run the agent on every alert k times, grade each run, and print pass rates.

uv run aml-eval run --runs 3                      # run, then grade
uv run aml-eval run --runs 1 --alert ALERT-0003   # one alert only
uv run aml-eval grade evals/runs/<file>.jsonl     # re-grade saved runs; no agent calls
uv run aml-eval label evals/runs/<file>.grades.jsonl   # label a sample of judge checks yourself
uv run aml-eval agreement evals/runs/<file>*.grades.jsonl   # each judge versus your labels
uv run aml-eval experiment --name baseline   # the same eval as a Langfuse experiment
"""

import argparse
import datetime as dt
import json
import sys
import textwrap
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from aml_agent.bank.mcp_client import mcp_tools
from aml_agent.config import Settings
from aml_agent.draft import SarDraft
from aml_agent.evals import agreement
from aml_agent.evals.dataset import Case, KeyFact, load_cases
from aml_agent.evals.graders import RUN_GRADERS, Grade, Record, fact_in_summary
from aml_agent.evals.judge import judge_fact
from aml_agent.evals.label import LABELS_PATH, label, read_jsonl
from aml_agent.evals.run import record_run
from aml_agent.investigation import build_investigation_graph, strict_serializer
from aml_agent.llm import get_chat_model, get_judge_model
from aml_agent.tracing import langfuse_client, tracing_handler
from langfuse import Langfuse

RUNS_DIR = Path("evals/runs")
JUDGE_ATTEMPTS = 3


def run(cases: list[Case], runs: int, settings: Settings) -> Path:
    # In memory is enough here: eval runs never resume, they stop at the review pause.
    graph = build_investigation_graph(
        get_chat_model(settings),
        mcp_tools(settings.bank_mcp_url, settings.bank_mcp_token.get_secret_value()),
        InMemorySaver(serde=strict_serializer()),
    )
    if handler := tracing_handler(settings):
        graph = graph.with_config(callbacks=[handler])
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"{stamp}_{settings.llm_model.replace(':', '-').replace('/', '-')}.jsonl"

    with path.open("w") as out:
        for case in cases:
            for i in range(1, runs + 1):
                record = record_run(case, i, settings.llm_model, graph, stamp, handler)
                out.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
                out.flush()
                status = "ERROR" if record["error"] else f"{record['tool_rounds']} tool rounds"
                print(
                    f"{case.alert_id} run {i}/{runs}: {status}, {record['seconds']}s",
                    file=sys.stderr,
                )
    print(f"Saved runs to {path}", file=sys.stderr)
    return path


def grade_fact(check: str, fact: KeyFact, text: str, judge: BaseChatModel) -> Grade:
    if fact.code_checkable:
        passed, detail = fact_in_summary(fact, text)
        return Grade(check, passed, "code", detail)
    if not text.strip():
        return Grade(check, False, "judge", "nothing to judge")
    for _ in range(JUDGE_ATTEMPTS):
        try:
            verdict = judge_fact(judge, fact.fact, text)
            return Grade(check, verdict.passed, "judge", verdict.reasoning)
        # Broad on purpose: an empty reply, bad JSON, or a timeout from the judge must not
        # abort the whole grading pass.
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
    return Grade(check, False, "judge", f"JUDGE ERROR after {JUDGE_ATTEMPTS} attempts: {error}")


def grade_draft_fact(number: int, fact: KeyFact, record: Record, judge: BaseChatModel) -> Grade:
    """The same fact check, on the SAR draft. A close has no draft, so the check is skipped."""
    check = f"fact {number} draft"
    grader = "code" if fact.code_checkable else "judge"
    recommendation = record.get("recommendation")
    if recommendation and recommendation["disposition"] == "close":
        return Grade(check, False, grader, "no draft for a close", skipped=True)
    if not record.get("draft"):
        reason = f" ({record['error']})" if record.get("error") else ""
        return Grade(check, False, grader, f"no draft{reason}")
    return grade_fact(check, fact, SarDraft.model_validate(record["draft"]).to_text(), judge)


def grade_record(record: Record, case: Case, judge: BaseChatModel) -> list[Grade]:
    """Every check on one run: the run graders, then each key fact in the summary and the draft."""
    grades = [grader(record, case) for grader in RUN_GRADERS]
    for n, fact in enumerate(case.key_facts, start=1):
        grades.append(grade_fact(f"fact {n}", fact, record["summary"], judge))
        grades.append(grade_draft_fact(n, fact, record, judge))
    return grades


def post_scores(langfuse: Langfuse, trace_id: str, grades: list[Grade], judge_model: str) -> None:
    """Attach each grade to the run's trace, so a failing check links to what the agent did."""
    for g in grades:
        if g.skipped:
            continue
        langfuse.create_score(
            trace_id=trace_id,
            name=g.check,
            value=float(g.passed),
            data_type="BOOLEAN",
            comment=g.detail or None,
            metadata={"grader": g.grader, "judge_model": judge_model},
            # The same ID on every re-grade with this judge, so Langfuse updates the score
            # instead of adding a second one.
            score_id=Langfuse.create_trace_id(seed=f"{trace_id}/{g.check}/{judge_model}"),
        )


def grade(path: Path, settings: Settings) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    cases = {c.alert_id: c for c in load_cases(alert_ids=sorted({r["alert_id"] for r in records}))}
    judge = get_judge_model(settings)
    langfuse = langfuse_client(settings)

    graded = []
    for record in records:
        case = cases[record["alert_id"]]
        print(f"Grading {record['alert_id']} run {record['run']}", file=sys.stderr)
        grades = grade_record(record, case, judge)
        if langfuse and record.get("trace_id"):
            post_scores(langfuse, record["trace_id"], grades, settings.judge_model)
        graded.append(
            {
                "alert_id": record["alert_id"],
                "run": record["run"],
                "model": record["model"],
                "judge_model": settings.judge_model,
                "grades": [asdict(g) for g in grades],
            }
        )

    # One grades file per judge, so re-grading with another judge keeps the earlier grades.
    judge_slug = settings.judge_model.replace(":", "-").replace("/", "-")
    out = path.with_name(f"{path.stem}.{judge_slug}.grades.jsonl")
    out.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded))
    print(f"Saved grades to {out}", file=sys.stderr)
    report(graded, cases)
    return graded


def report(graded: list[dict[str, Any]], cases: dict[str, Case]) -> None:
    by_alert: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run_grades in graded:
        by_alert[run_grades["alert_id"]].append(run_grades)

    first = graded[0]
    print(
        f"\n{first['model']} · judge {first['judge_model']} (not yet validated against your labels)"
    )
    for alert_id, runs in by_alert.items():
        k = len(runs)
        clean = sum(all(g["passed"] or g["skipped"] for g in r["grades"]) for r in runs)
        print(f"\n{alert_id} · {k} runs · every check passed in {clean}/{k}")
        for i, check in enumerate(runs[0]["grades"]):
            passes = sum(r["grades"][i]["passed"] for r in runs)
            skipped = sum(r["grades"][i]["skipped"] for r in runs)
            label = check["check"]
            if label.startswith("fact "):
                fact = cases[alert_id].key_facts[int(label.split()[1]) - 1].fact
                label += f" ({check['grader']}): {textwrap.shorten(fact, 60)}"
            print(f"  {pass_rate(passes, k - skipped, skipped)}  {label}")
            for r in runs:
                g = r["grades"][i]
                if not g["passed"] and not g["skipped"] and g["detail"]:
                    print(f"          run {r['run']}: {textwrap.shorten(g['detail'], 110)}")


def pass_rate(passes: int, applicable: int, skipped: int) -> str:
    """'3/5', or with skipped runs left out of the count: '3/3 (2 skipped)', 'n/a (5 skipped)'."""
    rate = f"{passes}/{applicable}" if applicable else "n/a"
    return f"{rate} ({skipped} skipped)" if skipped else rate


def main() -> None:
    parser = argparse.ArgumentParser(prog="aml-eval", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="run the agent on each alert, then grade")
    run_cmd.add_argument("--runs", type=int, default=3, help="runs per alert (default 3)")
    run_cmd.add_argument("--alert", action="append", help="only this alert ID (repeatable)")
    grade_cmd = commands.add_parser("grade", help="re-grade a saved runs file")
    grade_cmd.add_argument("path", type=Path)
    label_cmd = commands.add_parser("label", help="label a sample of judge checks, blind")
    label_cmd.add_argument("grades", type=Path, help="a grades file, to sample its judge checks")
    label_cmd.add_argument("-n", type=int, default=20, help="checks to label (default 20)")
    agree_cmd = commands.add_parser("agreement", help="compare judges with your labels")
    agree_cmd.add_argument("grades", type=Path, nargs="+", help="grades files, one per judge")
    exp_cmd = commands.add_parser("experiment", help="run the eval as a Langfuse experiment")
    exp_cmd.add_argument("--name", required=True, help="the experiment run's name")
    args = parser.parse_args()

    if args.command == "label":
        label(args.grades, args.n)
        return
    if args.command == "agreement":
        labels = read_jsonl(LABELS_PATH)
        for path in args.grades:
            runs = path.name.split(".")[0] + ".jsonl"
            mine = [lab for lab in labels if lab["runs"] == runs]
            for text, some in agreement.by_text(mine).items():
                agreement.report(agreement.agreement(some, read_jsonl(path)), text)
        return

    settings = Settings()
    if args.command == "experiment":
        # Imported here: the experiment module imports this one.
        from aml_agent.evals.experiment import run_experiment

        run_experiment(args.name, settings)
        return
    if args.command == "run":
        path = run(load_cases(alert_ids=args.alert), args.runs, settings)
    else:
        path = args.path
    grade(path, settings)
