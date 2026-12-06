"""Read-only, task-shaped tools the evidence agent can call.

Each tool returns compact JSON with readable values (names, dates, dollar amounts),
and any totals are computed here, never by the model.
"""

import datetime as dt
import json
import sqlite3
from collections import defaultdict
from decimal import Decimal
from typing import Literal

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from aml_agent.bank.db import cents_to_decimal

TxnType = Literal[
    "cash_deposit", "cash_withdrawal", "wire_in", "wire_out", "ach_in", "ach_out", "card_purchase"
]

CUSTOMER_ID = Field(
    pattern=r"^C-\d{4}$", description="Customer ID copied exactly from the alert, e.g. 'C-1042'."
)


class CustomerProfileArgs(BaseModel):
    customer_id: str = CUSTOMER_ID


class SearchTransactionsArgs(BaseModel):
    customer_id: str = CUSTOMER_ID
    start_date: dt.date = Field(description="First day to include, YYYY-MM-DD.")
    end_date: dt.date = Field(description="Last day to include, YYYY-MM-DD.")
    types: list[TxnType] | None = Field(
        default=None, description="Only these transaction types. Omit for all types."
    )
    counterparty: str | None = Field(
        default=None, description="Only transactions with this exact counterparty name."
    )
    min_amount: Decimal | None = Field(
        default=None, ge=0, description="Only transactions of at least this many USD."
    )
    limit: int = Field(default=50, ge=1, le=200, description="Maximum transactions to return.")

    # A field validator, not a model validator: ToolNode only reports errors tied to a field,
    # so a model-level message would reach the model as a blank error.
    @field_validator("end_date")
    @classmethod
    def _check_range(cls, end_date: dt.date, info: ValidationInfo) -> dt.date:
        start_date = info.data.get("start_date")
        if start_date and end_date < start_date:
            raise ValueError(f"end_date must be on or after start_date ({start_date})")
        return end_date


def _to_json(payload: dict) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False)


def build_tools(conn: sqlite3.Connection) -> list[BaseTool]:
    """Create the tools bound to a database connection."""

    def _require_customer(customer_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
        if row is None:
            raise ToolException(
                f"No customer with ID {customer_id!r}. Copy the customer ID exactly from the alert."
            )
        return row

    def get_customer_profile(customer_id: str) -> str:
        customer = _require_customer(customer_id)
        cases = conn.execute(
            "SELECT case_id, opened_on, rule, disposition, notes FROM prior_cases "
            "WHERE customer_id = ? ORDER BY opened_on",
            (customer_id,),
        ).fetchall()
        activity = defaultdict(lambda: {"count": 0, "total": Decimal("0.00")})
        for row in conn.execute(
            "SELECT type, amount_cents FROM transactions WHERE customer_id = ?", (customer_id,)
        ):
            activity[row["type"]]["count"] += 1
            activity[row["type"]]["total"] += cents_to_decimal(row["amount_cents"])
        first, last = conn.execute(
            "SELECT MIN(date), MAX(date) FROM transactions WHERE customer_id = ?", (customer_id,)
        ).fetchone()

        return _to_json(
            {
                "customer_id": customer["customer_id"],
                "name": customer["name"],
                "kind": customer["kind"],
                "occupation": customer["occupation"],
                "country": customer["country"],
                "risk_rating": customer["risk_rating"],
                "customer_since": customer["opened_on"],
                "expected_activity": customer["expected_activity"],
                "prior_cases": [dict(case) for case in cases],
                "activity_by_type": {"period": f"{first} to {last}", **activity},
            }
        )

    def search_transactions(
        customer_id: str,
        start_date: dt.date,
        end_date: dt.date,
        types: list[TxnType] | None = None,
        counterparty: str | None = None,
        min_amount: Decimal | None = None,
        limit: int = 50,
    ) -> str:
        _require_customer(customer_id)
        sql = "SELECT * FROM transactions WHERE customer_id = ? AND date BETWEEN ? AND ?"
        params: list = [customer_id, start_date.isoformat(), end_date.isoformat()]
        if types:
            sql += f" AND type IN ({', '.join('?' * len(types))})"
            params += types
        if counterparty:
            sql += " AND counterparty = ?"
            params.append(counterparty)
        if min_amount is not None:
            sql += " AND amount_cents >= ?"
            params.append(int(min_amount * 100))
        rows = conn.execute(sql + " ORDER BY date, txn_id", params).fetchall()

        shown = rows[:limit]
        payload = {
            "customer_id": customer_id,
            "period": f"{start_date} to {end_date}",
            "matched": len(rows),
            "total_amount_matched": sum(
                (cents_to_decimal(r["amount_cents"]) for r in rows), Decimal("0.00")
            ),
            "transactions": [
                {
                    "date": r["date"],
                    "type": r["type"],
                    "amount": cents_to_decimal(r["amount_cents"]),
                    "counterparty": r["counterparty"],
                    "branch": r["branch"],
                    "memo": r["memo"],
                }
                for r in shown
            ],
        }
        if len(rows) > limit:
            payload["note"] = (
                f"Showing the first {limit} of {len(rows)} by date. "
                "Narrow the date range or add filters "
                "(types, counterparty, min_amount) to see the rest."
            )
        return _to_json(payload)

    return [
        StructuredTool.from_function(
            get_customer_profile,
            name="get_customer_profile",
            description=(
                "Get everything the bank knows about one customer in a single call: "
                "background record, risk rating, expected activity, prior AML cases, and a "
                "count and total of their transactions by type. Call this first for the "
                "alerted customer."
            ),
            args_schema=CustomerProfileArgs,
            handle_tool_error=True,
        ),
        StructuredTool.from_function(
            search_transactions,
            name="search_transactions",
            description=(
                "Search one customer's transactions in a date range, with optional filters. "
                "Returns matching transactions (date, type, amount in USD, counterparty, branch, "
                "memo) and the total of all matches. Use filters to keep results small, e.g. "
                "types=['wire_out'] to see where money went."
            ),
            args_schema=SearchTransactionsArgs,
            handle_tool_error=True,
        ),
    ]
