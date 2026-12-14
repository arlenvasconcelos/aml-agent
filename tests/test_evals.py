import json
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from aml_agent.evals.agreement import agreement, by_text, rate
from aml_agent.evals.cli import grade_draft_fact, grade_fact, pass_rate, post_scores
from aml_agent.evals.dataset import KeyFact, load_cases
from aml_agent.evals.experiment import case_of
from aml_agent.evals.graders import (
    Grade,
    amounts_in,
    cited_evidence_grounded,
    draft_grounded,
    fact_in_summary,
    followed_the_money,
    grounded,
    normalize,
    right_disposition,
    stopped_on_its_own,
)
from aml_agent.evals.label import judge_checks, stratified_sample, text_to_label
from aml_agent.evals.run import tool_calls


@pytest.fixture(scope="module")
def cases():
    return {case.alert_id: case for case in load_cases()}


def make_record(**overrides):
    return {
        "error": None,
        "summary": "",
        "tool_rounds": 2,
        "max_tool_rounds": 6,
        "tool_calls": [],
    } | overrides


def test_every_alert_has_an_answer_key(cases):
    assert sorted(cases) == ["ALERT-0001", "ALERT-0002", "ALERT-0003"]
    assert {c.expected_disposition for c in cases.values()} == {"recommend_sar", "close"}


def test_answer_key_amounts_exist_in_the_bank(cases, conn):
    """A typo in an answer key would fail every run and look like an agent bug."""
    real_cents = {
        row[0]
        for row in conn.execute(
            "SELECT amount_cents FROM transactions UNION "
            # One customer's same-type transactions within a week, e.g. a run of cash deposits.
            "SELECT SUM(b.amount_cents) FROM transactions a JOIN transactions b "
            "ON b.customer_id = a.customer_id AND b.type = a.type "
            "AND b.date BETWEEN a.date AND date(a.date, '+7 days') GROUP BY a.txn_id"
        )
    }
    for case in cases.values():
        for fact in case.key_facts:
            for amount in {a for amount_set in fact.amount_sets for a in amount_set}:
                assert int(amount * 100) in real_cents, f"{case.alert_id}: {amount} not in bank"


def test_answer_key_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        KeyFact(fact="x", amount=["100.00"])


def test_normalize_turns_typographic_dashes_and_spaces_plain():
    assert (
        normalize("C\u20113402 on 2026\u201111\u201112,\xa0wired") == "C-3402 on 2026-11-12, wired"
    )


def test_amounts_compare_equal_across_formats():
    assert {Decimal("9400"), Decimal("27500.5")} <= amounts_in("$9,400.00 and 27500.50 USD")


def test_amounts_read_typographic_thousands_spaces_but_not_plain_ones():
    assert Decimal("38400") in amounts_in("totalling $38\u202f400.00")
    assert Decimal("4400") not in amounts_in("4 400-dollar deposits")


def test_fact_in_summary_needs_an_amount_set_and_every_snippet():
    fact = KeyFact(fact="x", amount_sets=[["27500.00"]], text=["Meridian"])
    assert fact_in_summary(fact, "Wired $27,500 to Meridian Holdings Ltd")[0]
    passed, detail = fact_in_summary(fact, "Wired $27,000 to Meridian Holdings Ltd")
    assert not passed
    assert "27500" in detail


@pytest.mark.parametrize(
    "summary, passed",
    [
        ("3 deposits totaling $28,150.00", True),
        ("Deposits of $9,400, $9,850 and $8,900", True),
        ("Deposits of $9,400 and $9,850", False),
    ],
)
def test_amounts_pass_as_a_total_or_as_all_its_parts(summary, passed):
    fact = KeyFact(fact="x", amount_sets=[["28150.00"], ["9400.00", "9850.00", "8900.00"]])
    assert fact_in_summary(fact, summary)[0] is passed


@pytest.mark.parametrize("summary", ["Jonas Weber also paid them", "C\u20113402 also paid them"])
def test_fact_text_accepts_any_listed_alternative(summary):
    fact = KeyFact(fact="x", text=[["C-3402", "Jonas Weber"]])
    assert fact_in_summary(fact, summary)[0]
    assert fact_in_summary(fact, "Another customer paid them") == (
        False,
        "missing ['C-3402 or Jonas Weber']",
    )


def test_followed_the_money_needs_a_successful_lookup(cases):
    case = cases["ALERT-0003"]
    call = {"name": "get_counterparty_profile", "args": {"name": "Baltic Horizon Trading OU"}}
    ok = make_record(tool_calls=[call | {"status": "success"}])
    failed = make_record(tool_calls=[call | {"status": "error"}])
    assert followed_the_money(ok, case).passed
    assert not followed_the_money(failed, case).passed


def test_hitting_the_budget_is_not_stopping_on_its_own(cases):
    assert stopped_on_its_own(make_record(tool_rounds=5), cases["ALERT-0001"]).passed
    assert not stopped_on_its_own(make_record(tool_rounds=6), cases["ALERT-0001"]).passed


SEARCH_OUTPUT = '{"period": "2026-11-15 to 2026-11-30", "transactions": [{"date": "2026-11-26"}]}'


def test_right_disposition_matches_the_answer_key(cases):
    close = make_record(recommendation={"disposition": "close"})
    assert right_disposition(close, cases["ALERT-0002"]).passed
    wrong = right_disposition(close, cases["ALERT-0001"])
    assert not wrong.passed
    assert wrong.detail == "recommended close, expected recommend_sar"


def test_right_disposition_fails_a_run_without_a_recommendation(cases):
    assert not right_disposition(make_record(), cases["ALERT-0002"]).passed
    assert not right_disposition(make_record(recommendation=None), cases["ALERT-0002"]).passed


def test_grounded_flags_a_date_no_source_contains(cases):
    record = make_record(
        summary="Payroll arrived on 2026-12-11; wire out on 2026-11-26; deposit on 2026-11-21.",
        tool_calls=[{"name": "search_transactions", "status": "success", "output": SEARCH_OUTPUT}],
    )
    grade = grounded(record, cases["ALERT-0001"])
    assert not grade.passed
    assert grade.detail == "dates not in alert or tools: ['2026-12-11']"


def test_grounded_passes_when_every_date_has_a_source(cases):
    record = make_record(
        summary="Between 2026-11-15 and 2026-11-30: deposit on 2026-11-21 (alert), "
        "wire out on 2026-11-26 (search_transactions).",
        tool_calls=[{"name": "search_transactions", "status": "success", "output": SEARCH_OUTPUT}],
    )
    assert grounded(record, cases["ALERT-0001"]).passed


def test_grounded_reads_non_breaking_hyphens_and_ignores_failed_tools(cases):
    ok = {"name": "search_transactions", "status": "success", "output": SEARCH_OUTPUT}
    failed = {"name": "search_transactions", "status": "error", "output": "2026-12-01 invalid"}
    record = make_record(summary="Wire on 2026‑11‑26.", tool_calls=[ok, failed])
    assert grounded(record, cases["ALERT-0001"]).passed
    record = make_record(summary="On 2026‑12‑01 and 2026‑12‑11.", tool_calls=[ok, failed])
    assert grounded(record, cases["ALERT-0001"]).detail == (
        "dates not in alert or tools: ['2026-12-01', '2026-12-11']"
    )


TRIAGE = {
    "transactions": [{"amount": "9400.00"}, {"amount": "9850.00"}],
    "total_amount": "19250.00",
}


def make_cited_record(*facts, summary="Wire of $27,500 to Meridian (search_transactions)."):
    return make_record(
        triage=TRIAGE,
        summary=summary,
        tool_calls=[{"name": "search_transactions", "status": "success", "output": ""}],
        recommendation={
            "cited_evidence": [{"fact": fact, "source": source} for fact, source in facts]
        },
    )


def test_cited_evidence_passes_amounts_from_the_triage_or_summary(cases):
    record = make_cited_record(
        ("Two deposits totaling $19,250.00: $9,400 and $9,850.", "alert"),
        ("A $27,500 wire went to Meridian.", "search_transactions"),
    )
    assert cited_evidence_grounded(record, cases["ALERT-0001"]).passed


def test_cited_evidence_flags_a_source_that_never_ran(cases):
    failed = {"name": "get_counterparty_profile", "status": "error", "output": ""}
    record = make_cited_record(("Meridian is new.", "get_counterparty_profile"))
    record["tool_calls"].append(failed)
    grade = cited_evidence_grounded(record, cases["ALERT-0001"])
    assert not grade.passed
    assert grade.detail == "cites get_counterparty_profile, which never ran successfully"


def test_cited_evidence_flags_an_amount_no_source_contains(cases):
    record = make_cited_record(("Wires of $27,500 and $31,000.", "search_transactions"))
    grade = cited_evidence_grounded(record, cases["ALERT-0001"])
    assert not grade.passed
    assert grade.detail == (
        "31000 in a search_transactions fact is in neither the triage nor the summary"
    )


def test_cited_evidence_fails_an_old_record_without_a_recommendation(cases):
    grade = cited_evidence_grounded(make_record(), cases["ALERT-0001"])
    assert not grade.passed
    assert grade.detail == "no recommendation (run predates Lesson 10)"


SAR_RECOMMENDATION = {
    "cited_evidence": [
        {"fact": "Cash deposits of $9,400 and $9,850 on 2026-11-19.", "source": "alert"}
    ],
    "rationale": "x",
    "disposition": "recommend_sar",
    "confidence": "high",
}


def make_draft_record(activity, recommendation=SAR_RECOMMENDATION):
    draft = {
        "subject": "Customer C-1042, alert ALERT-0001.",
        "activity": activity,
        "red_flags": "Two deposits just under the threshold.",
        "conclusion": "File a SAR.",
    }
    return make_record(
        triage={"alert_id": "ALERT-0001", "customer_id": "C-1042"},
        recommendation=recommendation,
        draft=draft,
    )


def test_draft_grounded_passes_numbers_copied_from_the_evidence(cases):
    record = make_draft_record("On 2026-11-19 the customer deposited $9,400.00 and $9,850.")
    assert draft_grounded(record, cases["ALERT-0001"]).passed


def test_draft_grounded_flags_a_total_the_model_added_up(cases):
    record = make_draft_record("Deposits of $9,400 and $9,850, $19,250 in total.")
    grade = draft_grounded(record, cases["ALERT-0001"])
    assert not grade.passed
    assert grade.detail == "numbers not in the cited evidence: ['19250']"


def test_draft_grounded_passes_a_close_without_a_draft(cases):
    close = SAR_RECOMMENDATION | {"disposition": "close"}
    assert draft_grounded(make_record(recommendation=close), cases["ALERT-0002"]).passed


def test_draft_grounded_fails_a_sar_without_a_draft(cases):
    record = make_record(recommendation=SAR_RECOMMENDATION)
    assert not draft_grounded(record, cases["ALERT-0001"]).passed


def test_a_key_fact_is_graded_on_the_draft_as_well_as_the_summary(cases):
    meridian_wire = cases["ALERT-0001"].key_facts[4]
    record = make_draft_record("A wire of $27,500.00 went to Meridian Holdings Ltd.")
    assert not grade_fact("fact 5", meridian_wire, record["summary"], judge=None).passed
    assert grade_draft_fact(5, meridian_wire, record, judge=None) == Grade("fact 5 draft", True)
    lost = grade_draft_fact(5, meridian_wire, make_draft_record("Deposits only."), judge=None)
    assert not lost.passed
    assert lost.detail == "missing ['27500.00', 'Meridian']"


def test_a_close_skips_its_draft_checks(cases):
    close = SAR_RECOMMENDATION | {"disposition": "close"}
    fact = cases["ALERT-0002"].key_facts[0]
    grade = grade_draft_fact(1, fact, make_record(recommendation=close), judge=None)
    assert grade.skipped
    assert not grade.passed


def test_a_sar_without_a_draft_fails_its_draft_checks(cases):
    fact = cases["ALERT-0001"].key_facts[0]
    record = make_record(recommendation=SAR_RECOMMENDATION, error="TimeoutError: draft")
    grade = grade_draft_fact(1, fact, record, judge=None)
    assert (grade.passed, grade.skipped) == (False, False)
    assert grade.detail == "no draft (TimeoutError: draft)"


def test_pass_rate_leaves_skipped_runs_out_of_the_count():
    assert pass_rate(3, 5, 0) == "3/5"
    assert pass_rate(3, 3, 2) == "3/3 (2 skipped)"
    assert pass_rate(0, 0, 5) == "n/a (5 skipped)"


def test_judge_checks_include_draft_checks():
    judge_fail = {"passed": False, "grader": "judge", "detail": "missing"}
    graded = [
        {
            "alert_id": "ALERT-0001",
            "run": 1,
            "grades": [
                {"check": "fact 3"} | judge_fail,
                {"check": "fact 3 draft"} | judge_fail,
                {"check": "fact 4 draft", "skipped": True} | judge_fail,
            ],
        }
    ]
    assert [c["check"] for c in judge_checks(graded)] == ["fact 3", "fact 3 draft"]


def test_labeling_shows_the_text_the_judge_read():
    record = make_draft_record("A wire of $27,500.00 went to Meridian.") | {"summary": "S"}
    assert text_to_label("fact 3", record) == ("EVIDENCE SUMMARY", "S")
    name, text = text_to_label("fact 3 draft", record)
    assert name == "SAR DRAFT"
    assert text.startswith("Subject\nCustomer C-1042") and "$27,500.00" in text


def test_agreement_splits_labels_on_summaries_from_labels_on_drafts():
    summary, draft = {"check": "fact 3"}, {"check": "fact 3 draft"}
    assert by_text([summary, draft]) == {"summary": [summary], "draft": [draft]}
    assert by_text([summary]) == {"summary": [summary]}


def test_tool_calls_pairs_each_call_with_its_result():
    messages = [
        AIMessage("", tool_calls=[{"name": "a", "args": {"x": 1}, "id": "1"}]),
        ToolMessage("bad", tool_call_id="1", status="error"),
        AIMessage("", tool_calls=[{"name": "b", "args": {}, "id": "2"}]),
        ToolMessage("ok", tool_call_id="2"),
        AIMessage("summary"),
    ]
    assert [(c["name"], c["status"], c["output"]) for c in tool_calls(messages)] == [
        ("a", "error", "bad"),
        ("b", "success", "ok"),
    ]


def test_judge_checks_skip_code_grades_missing_summaries_and_judge_errors():
    graded = [
        {
            "alert_id": "ALERT-0001",
            "run": 1,
            "grades": [
                {"check": "fact 1", "passed": True, "grader": "code", "detail": ""},
                {"check": "fact 3", "passed": False, "grader": "judge", "detail": "missing"},
                {
                    "check": "fact 4",
                    "passed": False,
                    "grader": "judge",
                    "detail": "nothing to judge",
                },
                {
                    "check": "fact 6",
                    "passed": False,
                    "grader": "judge",
                    "detail": "JUDGE ERROR after 3",
                },
            ],
        }
    ]
    assert judge_checks(graded) == [
        {"alert_id": "ALERT-0001", "run": 1, "check": "fact 3", "passed": False}
    ]


def test_stratified_sample_takes_up_to_half_fails():
    checks = [{"run": i, "passed": i >= 3} for i in range(30)]  # 3 fails, 27 passes
    sample = stratified_sample(checks, 10)
    assert len(sample) == 10
    assert sum(not c["passed"] for c in sample) == 3
    assert sample == stratified_sample(checks, 10)  # same seed, same sample

    many_fails = [{"run": i, "passed": i >= 20} for i in range(30)]
    assert sum(not c["passed"] for c in stratified_sample(many_fails, 10)) == 5


def make_label(run, passed):
    return {
        "alert_id": "ALERT-0001",
        "run": run,
        "check": "fact 3",
        "fact": "F",
        "passed": passed,
        "reason": "why",
    }


def make_graded(verdicts):
    """verdicts: {run: judge passed?}, all for ALERT-0001 fact 3."""
    return [
        {
            "alert_id": "ALERT-0001",
            "run": run,
            "judge_model": "judge-x",
            "grades": [
                {"check": "fact 3", "passed": passed, "grader": "judge", "detail": "said so"}
            ],
        }
        for run, passed in verdicts.items()
    ]


LABELS = [make_label(1, True), make_label(2, True), make_label(3, False), make_label(4, False)]


def test_a_perfect_judge_agrees_on_everything():
    result = agreement(LABELS, make_graded({1: True, 2: True, 3: False, 4: False}))
    assert (result.agree_on_pass, result.your_passes) == (2, 2)
    assert (result.agree_on_fail, result.your_fails) == (2, 2)
    assert result.disagreements == []


def test_an_always_pass_judge_has_a_tnr_of_zero():
    result = agreement(LABELS, make_graded({1: True, 2: True, 3: True, 4: True}))
    assert rate(result.agree_on_pass, result.your_passes, "passes") == "2/2 (100%)"
    assert rate(result.agree_on_fail, result.your_fails, "fails") == "0/2 (0%)"
    assert [d["run"] for d in result.disagreements] == [3, 4]
    assert result.disagreements[0]["judge_reasoning"] == "said so"


def test_labels_without_a_matching_grade_are_skipped():
    result = agreement(LABELS + [make_label(99, False)], make_graded({1: True, 3: False}))
    assert (result.your_passes, result.your_fails) == (1, 1)


def test_tnr_without_labeled_fails_is_not_a_number():
    result = agreement([make_label(1, True)], make_graded({1: True}))
    assert rate(result.agree_on_fail, result.your_fails, "fails") == (
        "can't be measured: you labeled no fails"
    )


def test_post_scores_sends_each_grade_once_and_skips_skipped_checks():
    class FakeLangfuse:
        def __init__(self):
            self.scores = []

        def create_score(self, **score):
            self.scores.append(score)

    grades = [
        Grade("right_disposition", True),
        Grade("fact 1", False, "judge", "missing the date"),
        Grade("fact 1 draft", False, "judge", "no draft for a close", skipped=True),
    ]
    langfuse = FakeLangfuse()
    post_scores(langfuse, "trace-1", grades, "terra")
    post_scores(langfuse, "trace-1", grades, "terra")

    first = [(s["name"], s["value"], s["comment"]) for s in langfuse.scores[:2]]
    assert first == [("right_disposition", 1.0, None), ("fact 1", 0.0, "missing the date")]
    # A re-grade reuses the score IDs, so Langfuse updates scores instead of adding new ones.
    assert [s["score_id"] for s in langfuse.scores[:2]] == [
        s["score_id"] for s in langfuse.scores[2:]
    ]


def test_a_case_survives_the_round_trip_through_a_langfuse_dataset_item():
    case = load_cases(alert_ids=["ALERT-0001"])[0]
    expected = json.loads(json.dumps(case.model_dump(mode="json", exclude={"alert_text"})))

    assert case_of({"alert_text": case.alert_text}, expected) == case
