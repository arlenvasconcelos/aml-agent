from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from aml_agent.recommend import Recommendation

SYSTEM_PROMPT = """\
You draft the narrative of a suspicious activity report for a human analyst to review and edit.
Write each section in plain, factual prose.

Use only the cited evidence you are given: no other facts, no guesses, no background knowledge.
Copy amounts, dates, names and identifiers exactly as the evidence writes them. Do not add up,
round or convert numbers: if the evidence gives no total, do not state one."""


class SarDraft(BaseModel):
    """A SAR narrative in fixed sections. Code joins them, so the shape never changes."""

    subject: str = Field(
        min_length=1, description="Who: the customer, their ID, and what the business or job is."
    )
    activity: str = Field(
        min_length=1,
        description="What, when and where: the transactions, with dates, amounts and places.",
    )
    red_flags: str = Field(
        min_length=1, description="Why it is suspicious: each concern, tied to the facts above."
    )
    conclusion: str = Field(min_length=1, description="What is recommended, in one sentence.")

    def to_text(self) -> str:
        sections = {
            "Subject": self.subject,
            "Activity": self.activity,
            "Red flags": self.red_flags,
            "Conclusion": self.conclusion,
        }
        return "\n\n".join(f"{title}\n{body}" for title, body in sections.items())


def evidence_text(alert_id: str, customer_id: str, recommendation: Recommendation) -> str:
    """Everything the draft may draw on: the case IDs and the cited facts with their sources."""
    facts = "\n".join(f"- {c.fact} ({c.source})" for c in recommendation.cited_evidence)
    return f"Alert: {alert_id}\nCustomer: {customer_id}\n\nCited evidence:\n{facts}"


def draft_report(
    alert_id: str, customer_id: str, recommendation: Recommendation, llm: BaseChatModel
) -> SarDraft:
    """Write the SAR narrative from the cited evidence only."""
    evidence = evidence_text(alert_id, customer_id, recommendation)
    result = llm.with_structured_output(SarDraft).invoke(
        [("system", SYSTEM_PROMPT), ("human", evidence)]
    )
    return SarDraft.model_validate(result)
