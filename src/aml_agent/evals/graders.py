"""Phase 2, code graders: each looks at one run record and returns pass or fail for one question."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from aml_agent.evals.dataset import Case, KeyFact

Record = dict[str, Any]


@dataclass(frozen=True)
class Grade:
    check: str
    passed: bool
    grader: str = "code"
    detail: str = ""


_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SPACE_SEPARATOR = re.compile(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}\b)")


def normalize(text: str) -> str:
    """Plain hyphens and single spaces. Models often write non-breaking ones, as in 'C‑3402'."""
    return " ".join(text.translate(_DASHES).split())


def amounts_in(text: str) -> set[Decimal]:
    """Every number in the text, so '$9,400', '9400' and '9400.00' all compare equal."""
    # Some models group thousands with a narrow or non-breaking space: '$38 400.00'.
    text = _SPACE_SEPARATOR.sub("", text)
    return {Decimal(match.replace(",", "")) for match in _AMOUNT.findall(normalize(text))}


def completed(record: Record, case: Case) -> Grade:
    passed = record["error"] is None and bool(record["summary"].strip())
    return Grade("completed", passed, detail=record["error"] or "")


def stopped_on_its_own(record: Record, case: Case) -> Grade:
    rounds, budget = record["tool_rounds"], record["max_tool_rounds"]
    return Grade("stopped_on_its_own", rounds < budget, detail=f"{rounds}/{budget} tool rounds")


def followed_the_money(record: Record, case: Case) -> Grade:
    looked_up = {
        normalize(call["args"].get("name", ""))
        for call in record["tool_calls"]
        if call["name"] == "get_counterparty_profile" and call["status"] == "success"
    }
    missing = [name for name in case.must_look_up if normalize(name) not in looked_up]
    detail = f"never looked up {missing}" if missing else ""
    return Grade("followed_the_money", not missing, detail=detail)


def grounded(record: Record, case: Case) -> Grade:
    """Every date in the summary must come from the alert or a successful tool output."""
    sources = [case.alert_text] + [
        call["output"] for call in record["tool_calls"] if call["status"] == "success"
    ]
    known = set(_DATE.findall(normalize(" ".join(sources))))
    invented = sorted(set(_DATE.findall(normalize(record["summary"]))) - known)
    detail = f"dates not in alert or tools: {invented}" if invented else ""
    return Grade("grounded", not invented, detail=detail)


def right_disposition(record: Record, case: Case) -> Grade:
    # Runs recorded before Lesson 10 have no recommendation.
    recommendation = record.get("recommendation")
    got = recommendation["disposition"] if recommendation else None
    expected = case.expected_disposition
    detail = "" if got == expected else f"recommended {got}, expected {expected}"
    return Grade("right_disposition", got == expected, detail=detail)


def fact_in_summary(fact: KeyFact, summary: str) -> tuple[bool, str]:
    """Code check for a key fact: one full set of amounts and every text snippet appear."""
    found = amounts_in(summary)
    summary = normalize(summary)
    missing_amounts = []
    if fact.amount_sets and not any(set(s) <= found for s in fact.amount_sets):
        missing_amounts.append(" or ".join("+".join(map(str, s)) for s in fact.amount_sets))
    missing_text = []
    for entry in fact.text:
        alternatives = (entry,) if isinstance(entry, str) else entry
        if not any(normalize(alt) in summary for alt in alternatives):
            missing_text.append(" or ".join(alternatives))
    missing = missing_amounts + missing_text
    return not missing, f"missing {missing}" if missing else ""


RUN_GRADERS: list[Callable[[Record, Case], Grade]] = [
    completed,
    stopped_on_its_own,
    followed_the_money,
    grounded,
    right_disposition,
]
