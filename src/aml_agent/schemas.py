import datetime
import re
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, computed_field

# Only unambiguous US formats: "9400", "9400.5", "$9,400.00".
# Anything else ("9.400,00") is rejected.
_US_AMOUNT = re.compile(r"\$?(\d{1,3}(,\d{3})*|\d+)(\.\d{1,2})?")


def _normalize_amount(value: object) -> object:
    """Strip the currency sign and thousands separators from a US-formatted amount."""
    if isinstance(value, str):
        value = value.strip()
        if not _US_AMOUNT.fullmatch(value):
            raise ValueError(f"amount {value!r} is not an unambiguous US amount like '$9,400.00'")
        return value.replace("$", "").replace(",", "")
    return value


# decimal_places=2 rejects sub-cent values first,
# so this only pads ("9400" -> "9400.00"), never rounds.
Amount = Annotated[
    Decimal,
    BeforeValidator(_normalize_amount),
    Field(decimal_places=2),
    AfterValidator(lambda d: d.quantize(Decimal("0.01"))),
]


class Transaction(BaseModel):
    """A single transaction listed in an alert."""

    date: datetime.date = Field(description="Transaction date, e.g. '2026-11-21'.")
    type: str = Field(description="Transaction type exactly as written, e.g. 'Cash deposit'.")
    branch: str = Field(description="Branch exactly as written, e.g. 'Branch 012'.")
    amount: Amount = Field(gt=0, description="Amount in USD exactly as written, e.g. '$9,400.00'.")


class AlertTriage(BaseModel):
    """Structured facts extracted from a raw monitoring alert."""

    alert_id: str = Field(description="Alert identifier exactly as written, e.g. 'ALERT-0001'.")
    customer_id: str = Field(description="Customer identifier exactly as written, e.g. 'C-1042'.")
    rule_triggered: str = Field(description="Name of the monitoring rule that fired.")
    transactions: list[Transaction] = Field(
        min_length=1, description="Every transaction listed in the alert, one entry each."
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="High if the alert says a deadline is near or the customer is high-risk."
    )
    summary: str = Field(max_length=300, description="One or two sentences, facts only.")

    @computed_field
    @property
    def transaction_count(self) -> int:
        return len(self.transactions)

    @computed_field
    @property
    def total_amount(self) -> Decimal:
        return sum((t.amount for t in self.transactions), Decimal(0))
