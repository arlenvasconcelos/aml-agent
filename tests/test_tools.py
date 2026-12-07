import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


def call(tools, name, /, **args) -> dict:
    return json.loads(tools[name].invoke(args))


def model_sees(tools, name, /, **args) -> str:
    """Run a tool call through ToolNode, as the agent loop does; return what the model reads."""
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode(list(tools.values())))
    graph.add_edge(START, "tools")
    request = AIMessage("", tool_calls=[{"name": name, "args": args, "id": "call-1"}])
    result = graph.compile().invoke({"messages": [request]})
    return result["messages"][-1].content


def test_profile_includes_prior_cases_and_activity(tools):
    profile = call(tools, "get_customer_profile", customer_id="C-2077")
    assert profile["name"] == "Marco's Pizzeria LLC"
    assert profile["prior_cases"][0]["disposition"] == "closed_false_positive"
    assert profile["activity_by_type"]["cash_deposit"]["count"] == 34


def test_search_filters_and_totals(tools):
    result = call(
        tools,
        "search_transactions",
        customer_id="C-1042",
        start_date="2026-11-20",
        end_date="2026-11-30",
        types=["cash_deposit"],
    )
    assert result["matched"] == 3
    assert result["total_amount_matched"] == "28150.00"
    assert {t["branch"] for t in result["transactions"]} == {"Branch 012", "Branch 019"}


def test_search_truncates_with_a_note(tools):
    result = call(
        tools,
        "search_transactions",
        customer_id="C-2077",
        start_date="2026-08-01",
        end_date="2026-11-30",
        limit=10,
    )
    assert len(result["transactions"]) == 10
    assert result["matched"] > 10
    assert "Narrow the date range" in result["note"]


def test_search_by_counterparty_normalizes_the_name(tools):
    result = call(
        tools,
        "search_transactions",
        customer_id="C-1042",
        start_date="2026-11-01",
        end_date="2026-11-30",
        counterparty="Meridian\xa0Holdings  Ltd",
    )
    assert [(t["date"], t["amount"]) for t in result["transactions"]] == [
        ("2026-11-26", "27500.00")
    ]


@pytest.mark.parametrize(
    "counterparty, expected",
    [
        ("any", "No counterparty named 'any'"),
        ("Oakridge", "'Oakridge Property Mgmt'"),
    ],
)
def test_search_rejects_unknown_counterparty_instead_of_matching_nothing(
    tools, counterparty, expected
):
    content = model_sees(
        tools,
        "search_transactions",
        customer_id="C-3315",
        start_date="2026-11-14",
        end_date="2026-11-21",
        counterparty=counterparty,
    )
    assert expected in content
    assert "matched" not in content


def test_unknown_customer_is_an_actionable_message_not_a_crash(tools):
    content = model_sees(tools, "get_customer_profile", customer_id="C-9999")
    assert "No customer with ID 'C-9999'" in content


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"start_date": "last week", "end_date": "2026-11-30"}, "start_date"),
        ({"start_date": "2026-11-30", "end_date": "2026-11-01"}, "end_date must be on or after"),
    ],
)
def test_bad_arguments_come_back_to_the_model(tools, args, expected):
    content = model_sees(tools, "search_transactions", customer_id="C-1042", **args)
    assert expected in content


def test_counterparty_profile_lists_every_customer_with_totals(tools):
    profile = call(tools, "get_counterparty_profile", name="Baltic Horizon Trading OU")
    assert profile["country"] == "EE"
    assert profile["our_customers_who_transacted"] == [
        {
            "customer_id": "C-3315",
            "customer_name": "Priya Nair",
            "transactions": 1,
            "total_amount": "37200.00",
            "types": ["wire_out"],
            "first_date": "2026-11-20",
            "last_date": "2026-11-20",
        },
        {
            "customer_id": "C-3402",
            "customer_name": "Jonas Weber",
            "transactions": 1,
            "total_amount": "14800.00",
            "types": ["wire_out"],
            "first_date": "2026-11-12",
            "last_date": "2026-11-12",
        },
    ]


@pytest.mark.parametrize(
    "name", ["Baltic\xa0Horizon\xa0Trading\xa0OU", "Baltic Horizon  Trading OU "]
)
def test_counterparty_name_ignores_whitespace_variants(tools, name):
    profile = call(tools, "get_counterparty_profile", name=name)
    assert profile["name"] == "Baltic Horizon Trading OU"
    assert len(profile["our_customers_who_transacted"]) == 2


def test_counterparty_totals_add_up_across_many_transactions(tools):
    profile = call(tools, "get_counterparty_profile", name="Raj & Meera Nair")
    [customer] = profile["our_customers_who_transacted"]
    assert customer["transactions"] == 4
    assert customer["total_amount"] == "4800.00"
    assert (customer["first_date"], customer["last_date"]) == ("2026-08-03", "2026-11-03")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Baltic Horizon", "'Baltic Horizon Trading OU'"),
        ("meridian", "'Meridian Holdings Ltd'"),
        ("Zzz Nothing Alike", "Copy the name exactly"),
    ],
)
def test_unknown_counterparty_suggests_close_matches_to_the_model(tools, name, expected):
    content = model_sees(tools, "get_counterparty_profile", name=name)
    assert f"No counterparty named {name!r}" in content
    assert expected in content


def test_counterparty_without_a_record_still_lists_who_transacted(tools):
    profile = call(tools, "get_counterparty_profile", name="Oakridge Property Mgmt")
    assert profile["kind"] is None
    assert "No record on file" in profile["note"]
    assert profile["customers_matched"] == 2
    assert [
        (c["customer_id"], c["transactions"], c["total_amount"])
        for c in profile["our_customers_who_transacted"]
    ] == [("C-1042", 4, "5800.00"), ("C-3402", 4, "4400.00")]


def test_counterparty_customer_list_truncates_with_a_note(tools):
    profile = call(tools, "get_counterparty_profile", name="Baltic Horizon Trading OU", limit=1)
    assert profile["customers_matched"] == 2
    assert [c["customer_id"] for c in profile["our_customers_who_transacted"]] == ["C-3315"]
    assert "Showing the 1 largest of 2 customers" in profile["note"]


@pytest.mark.parametrize("name", ["", "   "])
def test_blank_counterparty_name_is_rejected_without_suggestions(tools, name):
    content = model_sees(tools, "get_counterparty_profile", name=name)
    assert "name" in content
    assert "Did you mean" not in content


def test_parallel_tool_calls_do_not_corrupt_each_other(tools):
    # The model often asks for several tools in one round, and ToolNode runs them in threads.
    profile = {"customer_id": "C-1042"}
    window = {"customer_id": "C-1042", "start_date": "2026-11-14", "end_date": "2026-12-02"}
    expected = (
        call(tools, "get_customer_profile", **profile),
        call(tools, "search_transactions", **window),
    )
    with ThreadPoolExecutor(2) as pool:
        for _ in range(1000):
            a = pool.submit(call, tools, "get_customer_profile", **profile)
            b = pool.submit(call, tools, "search_transactions", **window)
            assert (a.result(), b.result()) == expected
