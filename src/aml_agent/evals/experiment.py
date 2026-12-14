"""The same eval, run inside Langfuse: the alerts as a dataset, each eval as an experiment.

Same agent, same alerts and same graders as `aml-eval run`, so the two can be compared as
workflows: what each shows, and where the results live. Needs the Langfuse keys in .env.

uv run aml-eval experiment --name baseline     # sync the dataset, run each alert once, grade
"""

import sys
from typing import Any

from langfuse.experiment import ExperimentItemResult
from langgraph.checkpoint.memory import InMemorySaver

from aml_agent.bank.mcp_client import mcp_tools
from aml_agent.config import Settings
from aml_agent.evals.cli import grade_record
from aml_agent.evals.dataset import Case, load_cases
from aml_agent.evals.run import record_run
from aml_agent.investigation import build_investigation_graph, strict_serializer
from aml_agent.llm import get_chat_model, get_judge_model
from aml_agent.tracing import langfuse_client, tracing_handler
from langfuse import Evaluation, Langfuse

DATASET = "aml-alerts"


def sync_dataset(langfuse: Langfuse, cases: list[Case]) -> None:
    """Upload the alerts and their answer keys. Item IDs are the alert IDs, so a re-sync updates."""
    langfuse.create_dataset(name=DATASET, description="Synthetic AML alerts with answer keys.")
    for case in cases:
        langfuse.create_dataset_item(
            dataset_name=DATASET,
            id=case.alert_id,
            input={"alert_text": case.alert_text},
            expected_output=case.model_dump(mode="json", exclude={"alert_text"}),
        )


def case_of(alert: dict[str, Any], expected: dict[str, Any]) -> Case:
    return Case.model_validate({**expected, "alert_text": alert["alert_text"]})


def run_experiment(name: str, settings: Settings) -> None:
    langfuse = langfuse_client(settings)
    if langfuse is None:
        sys.exit("The Langfuse keys aren't set in .env.")
    sync_dataset(langfuse, load_cases())

    graph = build_investigation_graph(
        get_chat_model(settings),
        mcp_tools(settings.bank_mcp_url, settings.bank_mcp_token.get_secret_value()),
        InMemorySaver(serde=strict_serializer()),
    ).with_config(callbacks=[tracing_handler(settings)])
    judge = get_judge_model(settings)

    def task(*, item, **_: Any) -> dict[str, Any]:
        case = case_of(item.input, item.expected_output)
        print(f"Running {case.alert_id}", file=sys.stderr)
        return record_run(case, 1, settings.llm_model, graph, f"experiment-{name}")

    def evaluate(*, input, output, expected_output, **_: Any) -> list[Evaluation]:
        grades = grade_record(output, case_of(input, expected_output), judge)
        return [
            Evaluation(
                name=g.check, value=float(g.passed), comment=g.detail or None, data_type="BOOLEAN"
            )
            for g in grades
            if not g.skipped
        ]

    def clean_runs(*, item_results: list[ExperimentItemResult], **_: Any) -> Evaluation:
        clean = sum(all(e.value for e in r.evaluations) for r in item_results)
        return Evaluation(
            name="every check passed",
            value=clean / len(item_results),
            comment=f"{clean}/{len(item_results)} alerts",
        )

    result = langfuse.get_dataset(DATASET).run_experiment(
        name=name,
        description=f"agent {settings.llm_model}, judge {settings.judge_model}",
        task=task,
        evaluators=[evaluate],
        run_evaluators=[clean_runs],
        # One at a time, like `aml-eval run`: the tools' sync wrappers and the SQLite bank.
        max_concurrency=1,
        metadata={"agent": settings.llm_model, "judge": settings.judge_model},
    )
    langfuse.flush()
    print(result.format())
