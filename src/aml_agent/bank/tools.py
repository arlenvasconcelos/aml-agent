"""Read-only, task-shaped tools the evidence agent can call.

Each tool returns compact JSON with readable values (names, dates, dollar amounts),
and any totals are computed here, never by the model.
"""

import datetime as dt
import difflib
import functools
import json
import sqlite3
import threading
from collections import defaultdict
from decimal import Decimal
from typing import Annotated, Literal

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field, StringConstraints, ValidationInfo, field_validator

from aml_agent.bank.db import cents_to_decimal

TxnType = Literal[
    "cash_deposit", "cash_withdrawal", "wire_in", "wire_out", "ach_in", "ach_out", "card_purchase"
]

CUSTOMER_ID = Field(
    pattern=r"^C-\d{4}$", description="Customer ID copied exactly from the alert, e.g. 'C-1042'."
)


# Stripped before the length check: a blank name would be "contained" in every known name.
CounterpartyName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CustomerProfileArgs(BaseModel):
    customer_id: str = CUSTOMER_ID


class SearchTransactionsArgs(BaseModel):
    customer_id: str = CUSTOMER_ID
    start_date: dt.date = Field(description="First day to include, YYYY-MM-DD.")
    end_date: dt.date = Field(description="Last day to include, YYYY-MM-DD.")
    types: list[TxnType] | None = Field(
        default=None, description="Only these transaction types. Omit for all types."
    )
    counterparty: CounterpartyName | None = Field(
        default=None,
        description="Only transactions with this exact counterparty name. "
        "Omit for all counterparties.",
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


class CounterpartyProfileArgs(BaseModel):
    name: CounterpartyName = Field(
        description="Counterparty name exactly as it appears in a transaction or the alert, "
        "e.g. 'Meridian Holdings Ltd'.",
    )
    limit: int = Field(default=20, ge=1, le=100, description="Maximum customers to return.")


def _to_json(payload: dict) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False)


def build_tools(conn: sqlite3.Connection) -> list[BaseTool]:
    """Create the tools bound to a database connection."""
    # The model can ask for several tools in one round, and ToolNode runs them in threads.
    # One sqlite3 connection is not safe to use from two threads at once.
    lock = threading.Lock()

    def one_at_a_time(tool_fn):
        @functools.wraps(tool_fn)
        def locked(*args, **kwargs):
            with lock:
                return tool_fn(*args, **kwargs)

        return locked

    def _require_customer(customer_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
        if row is None:
            raise ToolException(
                f"No customer with ID {customer_id!r}. Copy the customer ID exactly from the alert."
            )
        return row

    def _require_counterparty(name: str) -> str:
        """Return the normalized name, or raise with suggestions if the bank has never seen it."""
        # Models sometimes emit non-breaking or doubled spaces; the name is the same either way.
        name = " ".join(name.split())
        known = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM counterparties UNION "
                "SELECT DISTINCT counterparty FROM transactions WHERE counterparty IS NOT NULL"
            )
        ]
        if name in known:
            return name
        contains = [k for k in known if name.casefold() in k.casefold()]
        similar = difflib.get_close_matches(name, known, n=5)
        suggestions = list(dict.fromkeys(contains + similar))[:5]
        hint = (
            f"Did you mean: {', '.join(map(repr, suggestions))}? Retry with the exact name."
            if suggestions
            else "Copy the name exactly as it appears in a transaction's counterparty field."
        )
        raise ToolException(f"No counterparty named {name!r}. {hint}")

    @one_at_a_time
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

    @one_at_a_time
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
        if counterparty is not None:
            sql += " AND counterparty = ?"
            params.append(_require_counterparty(counterparty))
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

    @one_at_a_time
    def get_counterparty_profile(name: str, limit: int = 20) -> str:
        name = _require_counterparty(name)
        record = conn.execute("SELECT * FROM counterparties WHERE name = ?", (name,)).fetchone()
        matched = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM transactions WHERE counterparty = ?", (name,)
        ).fetchone()[0]

        customers = conn.execute(
            "SELECT t.customer_id, c.name, COUNT(*) AS transactions, "
            "SUM(t.amount_cents) AS total_cents, GROUP_CONCAT(DISTINCT t.type) AS types, "
            "MIN(t.date) AS first_date, MAX(t.date) AS last_date "
            "FROM transactions t JOIN customers c USING (customer_id) "
            "WHERE t.counterparty = ? GROUP BY t.customer_id "
            "ORDER BY total_cents DESC, t.customer_id LIMIT ?",
            (name, limit),
        ).fetchall()

        notes = []
        if record is None:
            notes.append(
                "No record on file for this counterparty (kind, country and notes unknown), "
                "but our customers below transacted with it."
            )
        if matched > limit:
            notes.append(
                f"Showing the {limit} largest of {matched} customers by total. "
                "Raise limit to see more."
            )

        payload = {
            "name": name,
            "kind": record["kind"] if record else None,
            "country": record["country"] if record else None,
            "notes": record["notes"] if record else None,
            "customers_matched": matched,
            "our_customers_who_transacted": [
                {
                    "customer_id": row["customer_id"],
                    "customer_name": row["name"],
                    "transactions": row["transactions"],
                    "total_amount": cents_to_decimal(row["total_cents"]),
                    "types": sorted(row["types"].split(",")),
                    "first_date": row["first_date"],
                    "last_date": row["last_date"],
                }
                for row in customers
            ],
        }
        if notes:
            payload["note"] = " ".join(notes)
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
        StructuredTool.from_function(
            get_counterparty_profile,
            name="get_counterparty_profile",
            description=(
                "Look up a person or company that our customers send money to or receive it "
                "from. Returns what the bank knows about it (individual or business, country, "
                "notes) and how many of our customers transacted with it, listing them largest "
                "total first with their number of transactions, total in USD, transaction "
                "types, and first and last dates. Use it to follow the money: a counterparty "
                "that several unrelated customers pay is a strong lead."
            ),
            args_schema=CounterpartyProfileArgs,
            handle_tool_error=True,
        ),
    ]
