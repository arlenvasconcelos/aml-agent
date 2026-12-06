import json

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


def call(tools, name, **args) -> dict:
    return json.loads(tools[name].invoke(args))


def model_sees(tools, name, **args) -> str:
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
