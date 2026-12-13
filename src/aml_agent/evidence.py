import datetime as dt
from collections.abc import Sequence
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolCall
from langchain_core.tools import BaseTool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from aml_agent.schemas import AlertTriage

SYSTEM_PROMPT = """\
You are the evidence-gathering step of an anti-money-laundering investigation.
Your job is to collect facts, not to decide the outcome.

The customer's profile and every transaction around the alert window, of all types, have
already been fetched for you: they are the first tool results. Read them carefully, including
transactions of a different type from the ones that triggered the alert.

1. If you need more history to compare against the customer's normal behavior, search for it.
2. Follow the money: if funds go to or come from a counterparty that matters, look into it.
3. Stop when you have the facts an investigator needs.

Then write an evidence summary: a bullet list of facts. After each fact, cite the tool it came from,
e.g. (search_transactions), or (alert) for the alert itself. Never state a fact you did not get
from a tool or the alert. Keep names, customer IDs and case numbers exactly as the tools give
them: never shorten one to "another customer" or "a prior case". When other customers dealt with
the same counterparty, give each one's name, ID and amount."""

MAX_TOOL_ROUNDS = 6

# Money often leaves days after it arrives, so look past the last alerted transaction too.
ALERT_WINDOW_MARGIN = dt.timedelta(days=7)

# Marks tool calls made by the workflow itself, so the audit trail and evals can tell them apart
# from calls the model chose.
WORKFLOW = "workflow"

BUDGET_EXHAUSTED = (
    "Tool budget used up. Do not request more tools. "
    "Write the evidence summary now, using only what you have gathered."
)


class EvidenceState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    triage: AlertTriage
    tool_rounds: int


def prefetch_calls(triage: AlertTriage) -> list[ToolCall]:
    """The lookups every investigation needs: the profile and the whole alert window."""
    dates = [t.date for t in triage.transactions]
    return [
        ToolCall(
            name="get_customer_profile",
            args={"customer_id": triage.customer_id},
            id="prefetch-profile",
        ),
        ToolCall(
            name="search_transactions",
            args={
                "customer_id": triage.customer_id,
                "start_date": (min(dates) - ALERT_WINDOW_MARGIN).isoformat(),
                "end_date": (max(dates) + ALERT_WINDOW_MARGIN).isoformat(),
                "limit": 200,
            },
            id="prefetch-alert-window",
        ),
    ]


def build_evidence_graph(
    llm: BaseChatModel, tools: Sequence[BaseTool], max_tool_rounds: int = MAX_TOOL_ROUNDS
) -> CompiledStateGraph:
    """Fixed lookups first, then an agent loop that runs until done or out of budget."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def prefetch(state: EvidenceState) -> dict:
        request = AIMessage("", name=WORKFLOW, tool_calls=prefetch_calls(state["triage"]))
        result = tool_node.invoke({"messages": [*state["messages"], request]})
        return {"messages": [request, *result["messages"]]}

    def agent(state: EvidenceState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        if state["tool_rounds"] >= max_tool_rounds:
            return {"messages": [llm.invoke([*messages, HumanMessage(BUDGET_EXHAUSTED)])]}
        return {"messages": [llm_with_tools.invoke(messages)]}

    def run_tools(state: EvidenceState) -> dict:
        result = tool_node.invoke({"messages": state["messages"]})
        return {"messages": result["messages"], "tool_rounds": state["tool_rounds"] + 1}

    graph = StateGraph(EvidenceState)
    graph.add_node("prefetch", prefetch)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "prefetch")
    graph.add_edge("prefetch", "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def gather_evidence(graph: CompiledStateGraph, triage: AlertTriage) -> list[AnyMessage]:
    """Run the loop for one alert and return the full message history (the audit trail)."""
    task = "Gather the evidence for this alert. Triage output:\n" + triage.model_dump_json(indent=2)
    result = graph.invoke({"messages": [HumanMessage(task)], "triage": triage, "tool_rounds": 0})
    return result["messages"]
