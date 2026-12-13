from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from aml_agent.schemas import AlertTriage

SYSTEM_PROMPT = """\
You are the recommendation step of an anti-money-laundering investigation.
Read the alert triage and the evidence summary, then recommend a disposition for a human
analyst to approve:
- recommend_sar: the evidence shows activity an investigator should report as suspicious.
- close: the evidence explains the activity, so there is nothing to report.

Use only facts stated in the triage or the evidence summary. Cite each fact you rely on with the
source the summary gives for it. Keep names, customer IDs and case numbers exactly as the summary
writes them: never shorten one to "another customer". Other customers who dealt with the same
counterparty are part of the evidence: cite each with their name, ID and amount. Weigh the facts
that explain the activity as well as the ones that raise concern."""


class CitedFact(BaseModel):
    fact: str = Field(description="One fact from the evidence, with its amounts, dates and IDs.")
    source: Literal[
        "alert", "get_customer_profile", "search_transactions", "get_counterparty_profile"
    ] = Field(description="Where the fact came from, as cited in the evidence summary.")


# Field order matters: the model writes the evidence and the reasoning before it commits to a
# disposition, so the decision follows from them instead of being justified after the fact.
class Recommendation(BaseModel):
    """A recommended disposition for one alert, for a human analyst to approve."""

    cited_evidence: list[CitedFact] = Field(
        min_length=1, description="The facts the recommendation rests on, for and against."
    )
    rationale: str = Field(description="Why these facts lead to the disposition, in 2-4 sentences.")
    disposition: Literal["recommend_sar", "close"]
    confidence: Literal["low", "medium", "high"] = Field(
        description="High only if the facts clearly point one way; low if they conflict or are "
        "missing."
    )


def recommend(triage: AlertTriage, evidence_summary: str, llm: BaseChatModel) -> Recommendation:
    """Turn the triage and the evidence summary into a cited, structured recommendation."""
    task = (
        f"Alert triage:\n{triage.model_dump_json(indent=2)}\n\n"
        f"Evidence summary:\n{evidence_summary}"
    )
    result = llm.with_structured_output(Recommendation).invoke(
        [("system", SYSTEM_PROMPT), ("human", task)]
    )
    return Recommendation.model_validate(result)
