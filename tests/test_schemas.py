from decimal import Decimal

import pytest
from pydantic import ValidationError

from aml_agent.config import Settings
from aml_agent.llm import get_chat_model, get_judge_model
from aml_agent.schemas import AlertTriage, Transaction

VALID = {
    "alert_id": "ALERT-0001",
    "customer_id": "C-1042",
    "rule_triggered": "CASH_STRUCTURING_5D",
    "transactions": [
        {"date": "2026-11-21", "type": "Cash deposit", "branch": "Branch 012", "amount": "9400.00"},
        {"date": "2026-11-23", "type": "Cash deposit", "branch": "Branch 019", "amount": "9850.00"},
        {"date": "2026-11-25", "type": "Cash deposit", "branch": "Branch 012", "amount": "8900.00"},
    ],
    "urgency": "medium",
    "summary": "Three cash deposits just under $10k at two branches in five days.",
}

TXN = VALID["transactions"][0]


def test_count_and_total_are_computed_from_transactions():
    triage = AlertTriage.model_validate(VALID)
    assert triage.transaction_count == 3
    assert triage.total_amount == Decimal("28150.00")
    assert str(triage.total_amount) == "28150.00"


def test_computed_fields_are_not_asked_of_the_llm():
    properties = AlertTriage.model_json_schema()["properties"]
    assert "transaction_count" not in properties
    assert "total_amount" not in properties


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("9400.00", Decimal("9400.00")),
        ("$9,400", Decimal("9400")),
        (9400.0, Decimal("9400.00")),
        ("28,150.00", Decimal("28150.00")),
        (" $9,400.00 ", Decimal("9400.00")),
    ],
)
def test_amount_is_normalized_to_cents(raw, expected):
    amount = Transaction.model_validate({**TXN, "amount": raw}).amount
    assert amount == expected
    assert str(amount) == str(expected.quantize(Decimal("0.01")))


@pytest.mark.parametrize(
    "raw", ["0", "-5", "nine thousand", "9.400,00", "9400.005", 9400.005, "9,40", "USD 9,400"]
)
def test_amount_rejects_invalid_values(raw):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**TXN, "amount": raw})


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("urgency", "critical"),
        ("transactions", []),
        ("summary", "x" * 301),
    ],
)
def test_schema_rejects_invalid_llm_output(field, bad_value):
    with pytest.raises(ValidationError):
        AlertTriage.model_validate({**VALID, field: bad_value})


def test_model_comes_from_settings():
    settings = Settings(
        _env_file=None, llm_provider="ollama", llm_model="qwen3.8:27b", llm_max_tokens=512
    )
    llm = get_chat_model(settings)
    assert llm.model == "qwen3.8:27b"
    assert llm.num_predict == 512
    assert llm.temperature is None


def test_openai_model_uses_the_responses_api_and_the_key_from_settings():
    settings = Settings(
        _env_file=None, llm_provider="openai", llm_model="gpt-6-luna", openai_api_key="sk-test"
    )
    llm = get_chat_model(settings)
    assert llm.model_name == "gpt-6-luna"
    assert llm.use_responses_api
    assert llm.openai_api_key.get_secret_value() == "sk-test"


def test_openai_without_a_key_fails_loudly():
    settings = Settings(_env_file=None, llm_provider="openai", openai_api_key=None)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_chat_model(settings)


def test_judge_can_use_a_different_provider_than_the_agent():
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        judge_provider="openai",
        judge_model="gpt-6-luna",
        openai_api_key="sk-test",
    )
    assert get_judge_model(settings).model_name == "gpt-6-luna"
