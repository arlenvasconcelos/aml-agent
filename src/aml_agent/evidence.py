from collections.abc import Sequence
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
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

1. Look up the alerted customer's profile.
2. Pull the transactions around the alert period, and enough history to compare against
   the customer's normal behavior.
3. Follow the money: if funds go to or come from a counterparty that matters, look into it.
4. Stop when you have the facts an investigator needs.

Then write an evidence summary: a bullet list of facts. After each fact, cite the tool it came from,
e.g. (search_transactions), or (alert) for the alert itself. Never state a fact you did not get
from a tool or the alert."""

MAX_TOOL_ROUNDS = 6

BUDGET_EXHAUSTED = (
    "Tool budget used up. Do not request more tools. "
    "Write the evidence summary now, using only what you have gathered."
)


class EvidenceState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int


def build_evidence_graph(
    llm: BaseChatModel, tools: Sequence[BaseTool], max_tool_rounds: int = MAX_TOOL_ROUNDS
) -> CompiledStateGraph:
    """An agent loop: the model calls tools until it is done or the budget runs out."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def agent(state: EvidenceState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        if state["tool_rounds"] >= max_tool_rounds:
            return {"messages": [llm.invoke([*messages, HumanMessage(BUDGET_EXHAUSTED)])]}
        return {"messages": [llm_with_tools.invoke(messages)]}

    def run_tools(state: EvidenceState) -> dict:
        result = tool_node.invoke({"messages": state["messages"]})
        return {"messages": result["messages"], "tool_rounds": state["tool_rounds"] + 1}

    graph = StateGraph(EvidenceState)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def gather_evidence(graph: CompiledStateGraph, triage: AlertTriage) -> list[AnyMessage]:
    """Run the loop for one alert and return the full message history (the audit trail)."""
    task = "Gather the evidence for this alert. Triage output:\n" + triage.model_dump_json(indent=2)
    result = graph.invoke({"messages": [HumanMessage(task)], "tool_rounds": 0})
    return result["messages"]
