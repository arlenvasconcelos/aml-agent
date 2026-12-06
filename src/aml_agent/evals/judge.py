"""Phase 2, LLM judge: decides whether a summary states a fact that code can't check exactly."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

JUDGE_PROMPT = """\
You grade an evidence summary written by an anti-money-laundering assistant.
Decide whether the summary states the given fact.

Pass: the fact is stated, even in different words or with rounded numbers.
Fail: the fact is missing, contradicted, or only vaguely hinted at.
Judge only this one fact. Ignore style and everything else in the summary."""


class Verdict(BaseModel):
    # Reasoning comes first so the model writes its argument before committing to a verdict.
    reasoning: str = Field(
        description="One or two sentences: where the summary states the fact, "
        "or what is missing or contradicted."
    )
    passed: bool = Field(description="True only if the summary states the fact.")


def judge_fact(judge: BaseChatModel, fact: str, summary: str) -> Verdict:
    structured = judge.with_structured_output(Verdict)
    reply = structured.invoke(
        [
            SystemMessage(JUDGE_PROMPT),
            HumanMessage(f"Fact:\n{fact}\n\nSummary:\n{summary}"),
        ]
    )
    return Verdict.model_validate(reply)
