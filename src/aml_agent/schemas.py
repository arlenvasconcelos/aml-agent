from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class AlertTriage(BaseModel):
    """Structured facts extracted from a raw monitoring alert."""

    alert_id: str = Field(description="Alert identifier exactly as written, e.g. 'ALERT-0001'.")
    customer_id: str = Field(description="Customer identifier exactly as written, e.g. 'C-1042'.")
    rule_triggered: str = Field(description="Name of the monitoring rule that fired.")
    transaction_count: int = Field(ge=1, description="Number of transactions listed in the alert.")
    total_amount: Decimal = Field(ge=0, description="Sum of the listed transaction amounts in USD.")
    urgency: Literal["low", "medium", "high"] = Field(
        description="High if the alert says a deadline is near or the customer is high-risk."
    )
    summary: str = Field(max_length=300, description="One or two sentences, facts only.")
