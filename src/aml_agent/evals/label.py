"""Human labels for judge checks: a blind, stratified sample to measure judges against."""

import json
import random
from pathlib import Path
from typing import Any

from aml_agent.draft import SarDraft
from aml_agent.evals.dataset import load_cases

LABELS_PATH = Path("evals/labels.jsonl")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def judge_checks(graded: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every real judge verdict in a grades file: no missing summaries, no judge errors."""
    return [
        {"alert_id": r["alert_id"], "run": r["run"], "check": g["check"], "passed": g["passed"]}
        for r in graded
        for g in r["grades"]
        if g["grader"] == "judge"
        and g["detail"] != "nothing to judge"
        # A close's draft checks are skipped: there is no draft to label.
        and not g.get("skipped")
        and not g["detail"].startswith("JUDGE ERROR")
    ]


def text_to_label(check: str, record: dict[str, Any]) -> tuple[str, str]:
    """The text the judge read for this check, with its name: the SAR draft or the summary."""
    if check.endswith(" draft"):
        return "SAR DRAFT", SarDraft.model_validate(record["draft"]).to_text()
    return "EVIDENCE SUMMARY", record["summary"]


def stratified_sample(checks: list[dict[str, Any]], n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Up to half fails, the rest passes, shuffled so the fails don't come in a block.

    Fails are rare, and without enough of them the judge's agreement on fails can't be measured.
    """
    rng = random.Random(seed)
    fails = [c for c in checks if not c["passed"]]
    passes = [c for c in checks if c["passed"]]
    picked = rng.sample(fails, min(len(fails), n // 2))
    picked += rng.sample(passes, min(len(passes), n - len(picked)))
    rng.shuffle(picked)
    return picked


def label(grades_path: Path, n: int) -> None:
    """Ask for a pass/fail and a reason per sampled check. The judge's verdict is never shown."""
    runs_path = grades_path.with_name(grades_path.name.split(".")[0] + ".jsonl")
    records = {(r["alert_id"], r["run"]): r for r in read_jsonl(runs_path)}
    cases = {c.alert_id: c for c in load_cases()}
    labeled = LABELS_PATH.exists() and read_jsonl(LABELS_PATH) or []
    done = {(lab["runs"], lab["alert_id"], lab["run"], lab["check"]) for lab in labeled}
    todo = [
        c
        for c in stratified_sample(judge_checks(read_jsonl(grades_path)), n)
        if (runs_path.name, c["alert_id"], c["run"], c["check"]) not in done
    ]

    with LABELS_PATH.open("a") as out:
        for i, c in enumerate(todo, start=1):
            fact = cases[c["alert_id"]].key_facts[int(c["check"].split()[1]) - 1].fact
            name, text = text_to_label(c["check"], records[(c["alert_id"], c["run"])])
            print(f"\n{'=' * 80}\n[{i}/{len(todo)}] {c['alert_id']} run {c['run']} · {name}\n")
            print(text)
            print(f"\nFACT: {fact}")
            print("Pass: the fact is stated, even in other words or with rounded numbers.")
            answer = ""
            while answer not in ("p", "f"):
                answer = input("Your verdict, p(ass) or f(ail): ").strip().lower()
            reason = input("Reason, one line: ").strip()
            label_row = {
                "runs": runs_path.name,
                "alert_id": c["alert_id"],
                "run": c["run"],
                "check": c["check"],
                "fact": fact,
                "passed": answer == "p",
                "reason": reason,
            }
            out.write(json.dumps(label_row, ensure_ascii=False) + "\n")
            out.flush()
    print(f"\nSaved {len(todo)} labels to {LABELS_PATH}")
