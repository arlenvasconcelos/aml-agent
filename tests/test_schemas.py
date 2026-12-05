from decimal import Decimal

import pytest
from pydantic import ValidationError

from aml_agent.config import Settings
from aml_agent.llm import get_chat_model
from aml_agent.schemas import AlertTriage

VALID = {
    "alert_id": "ALERT-0001",
    "customer_id": "C-1042",
    "rule_triggered": "CASH_STRUCTURING_5D",
    "transaction_count": 3,
    "total_amount": "28150.00",
    "urgency": "medium",
    "summary": "Three cash deposits just under $10k at two branches in five days.",
}


def test_valid_triage_parses_amount_as_exact_decimal():
    triage = AlertTriage.model_validate(VALID)
    assert triage.total_amount == Decimal("28150.00")


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("urgency", "critical"),
        ("transaction_count", 0),
        ("total_amount", "-5"),
        ("summary", "x" * 301),
    ],
)
def test_schema_rejects_invalid_llm_output(field, bad_value):
    with pytest.raises(ValidationError):
        AlertTriage.model_validate({**VALID, field: bad_value})


def test_model_comes_from_settings():
    llm = get_chat_model(Settings(llm_model="qwen3.8:27b"))
    assert llm.model == "qwen3.8:27b"
