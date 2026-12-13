"""How often a judge agrees with your labels: on your passes (TPR) and on your fails (TNR)."""

import textwrap
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Agreement:
    judge_model: str
    agree_on_pass: int = 0
    agree_on_fail: int = 0
    your_passes: int = 0
    your_fails: int = 0
    disagreements: list[dict[str, Any]] = field(default_factory=list)


def agreement(labels: list[dict[str, Any]], graded: list[dict[str, Any]]) -> Agreement:
    """Compare one judge's grades with your labels. Checks you didn't label are ignored."""
    labeled = {(lab["alert_id"], lab["run"], lab["check"]): lab for lab in labels}
    result = Agreement(graded[0]["judge_model"])
    for record in graded:
        for grade in record["grades"]:
            label = labeled.get((record["alert_id"], record["run"], grade["check"]))
            if grade["grader"] != "judge" or label is None:
                continue
            if label["passed"]:
                result.your_passes += 1
                result.agree_on_pass += grade["passed"]
            else:
                result.your_fails += 1
                result.agree_on_fail += not grade["passed"]
            if grade["passed"] != label["passed"]:
                result.disagreements.append({**label, "judge_reasoning": grade["detail"]})
    return result


def by_text(labels: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Labels on summaries and on drafts, apart: a judge good on one may not be on the other.
    A text with no labels is left out."""
    split = {
        "summary": [lab for lab in labels if not lab["check"].endswith(" draft")],
        "draft": [lab for lab in labels if lab["check"].endswith(" draft")],
    }
    return {text: some for text, some in split.items() if some}


def rate(agreed: int, total: int, labeled: str) -> str:
    if total == 0:
        return f"can't be measured: you labeled no {labeled}"
    return f"{agreed}/{total} ({agreed / total:.0%})"


def report(result: Agreement, text: str) -> None:
    labeled = result.your_passes + result.your_fails
    print(f"\n{result.judge_model} · {text} · {labeled} labeled checks")
    print(f"  TPR {rate(result.agree_on_pass, result.your_passes, 'passes')}  on your passes")
    print(f"  TNR {rate(result.agree_on_fail, result.your_fails, 'fails')}  on your fails")
    for d in result.disagreements:
        you, judge = ("pass", "fail") if d["passed"] else ("fail", "pass")
        print(f"\n  {d['alert_id']} run {d['run']} {d['check']} · you: {you}, judge: {judge}")
        print(f"    fact:  {d['fact']}")
        print(f"    you:   {d['reason']}")
        print(f"    judge: {textwrap.shorten(d['judge_reasoning'], 200)}")
