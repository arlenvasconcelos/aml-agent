from langchain_core.language_models import BaseChatModel

from aml_agent.schemas import AlertTriage

SYSTEM_PROMPT = """\
You are the intake step of an anti-money-laundering investigation.
Extract the requested fields from the alert below.
Use only facts stated in the alert. Do not guess missing values."""


def triage_alert(alert_text: str, llm: BaseChatModel) -> AlertTriage:
    """Turn a free-text alert into a validated AlertTriage object."""
    structured_llm = llm.with_structured_output(AlertTriage)
    result = structured_llm.invoke([("system", SYSTEM_PROMPT), ("human", alert_text)])
    return AlertTriage.model_validate(result)
