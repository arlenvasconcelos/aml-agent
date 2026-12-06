from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from aml_agent.evidence import build_evidence_graph, gather_evidence
from aml_agent.schemas import AlertTriage
from tests.test_schemas import VALID


class AlwaysCallsTools(BaseChatModel):
    """A fake model that requests a tool on every turn it is allowed to."""

    turns: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools_bound": True})

    tools_bound: bool = False

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.tools_bound:
            call = {"name": "get_customer_profile", "args": {"customer_id": "C-1042"}, "id": "x"}
            message = AIMessage("", tool_calls=[{**call, "id": f"call-{len(messages)}"}])
        else:
            message = AIMessage("Evidence summary: ...")
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_loop_stops_at_the_tool_budget_and_still_summarizes(tools):
    graph = build_evidence_graph(AlwaysCallsTools(), list(tools.values()), max_tool_rounds=3)
    messages = gather_evidence(graph, AlertTriage.model_validate(VALID))

    assert sum(isinstance(m, ToolMessage) for m in messages) == 3
    assert isinstance(messages[-1], AIMessage)
    assert not messages[-1].tool_calls
    assert messages[-1].content == "Evidence summary: ..."
