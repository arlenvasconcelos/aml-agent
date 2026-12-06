"""Build the fictional bank: a few hand-designed scenarios on top of deterministic background noise.

Each scenario is an alert with a known correct outcome (see data/answer_keys.json).
Run with `uv run aml-seed`. Same code, same database, every time.
"""

import datetime as dt
import random
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from aml_agent.bank.db import DEFAULT_DB_PATH, SCHEMA

HISTORY_START = dt.date(2026, 8, 1)
HISTORY_END = dt.date(2026, 11, 27)


@dataclass
class Txn:
    customer_id: str
    date: dt.date
    type: str
    amount: Decimal | float | str
    counterparty: str | None = None
    branch: str | None = None
    memo: str | None = None

    def __post_init__(self) -> None:
        # Via str(), so 9400.0 becomes exactly Decimal("9400.00"), never 9399.999...
        self.amount = Decimal(str(self.amount)).quantize(Decimal("0.01"))

    @property
    def amount_cents(self) -> int:
        return int(self.amount * 100)


@dataclass
class Bank:
    customers: list[tuple] = field(default_factory=list)
    counterparties: list[tuple] = field(default_factory=list)
    txns: list[Txn] = field(default_factory=list)
    prior_cases: list[tuple] = field(default_factory=list)


def _days(start: dt.date = HISTORY_START, end: dt.date = HISTORY_END) -> Iterator[dt.date]:
    day = start
    while day <= end:
        yield day
        day += dt.timedelta(days=1)


def _salaried_background(
    bank: Bank, rng: random.Random, customer_id: str, employer: str, pay: float, rent: float
) -> None:
    """Biweekly payroll, monthly rent, a few card purchases a week."""
    for day in _days():
        if day.weekday() == 4 and (day - HISTORY_START).days % 14 < 7:
            bank.txns.append(Txn(customer_id, day, "ach_in", pay, employer, memo="Payroll"))
        if day.day == 1:
            # Deliberately has no counterparties record: tests rely on one unrecorded payee.
            bank.txns.append(Txn(customer_id, day, "ach_out", rent, "Oakridge Property Mgmt"))
        if rng.random() < 0.4:
            amount = round(rng.uniform(12, 180), 2)
            bank.txns.append(Txn(customer_id, day, "card_purchase", amount, memo="Card purchase"))


def scenario_structuring(bank: Bank) -> None:
    """ALERT-0001. Cash just under $10k at two branches, then wired abroad. Expected: SAR."""
    rng = random.Random("C-1042")
    bank.customers.append(
        (
            "C-1042",
            "Dana Whitfield",
            "individual",
            "Dental hygienist",
            "US",
            "medium",
            "2019-03-14",
            "Payroll about $2,600 biweekly from Brightsmile Dental; rent $1,450/month; "
            "cash deposits rare, under $500/month.",
        )
    )
    bank.counterparties += [
        ("Brightsmile Dental", "business", "US", "Dental practice, employer of C-1042.", None),
        (
            "Meridian Holdings Ltd",
            "business",
            "CY",
            "Incorporated in Cyprus 2025; no public website; no prior relationship with the bank.",
            None,
        ),
    ]
    _salaried_background(bank, rng, "C-1042", "Brightsmile Dental", 2612.40, 1450.00)
    bank.txns += [
        Txn("C-1042", dt.date(2026, 9, 12), "cash_deposit", 240.00, branch="Branch 012"),
        Txn("C-1042", dt.date(2026, 11, 21), "cash_deposit", 9400.00, branch="Branch 012"),
        Txn("C-1042", dt.date(2026, 11, 23), "cash_deposit", 9850.00, branch="Branch 019"),
        Txn("C-1042", dt.date(2026, 11, 25), "cash_deposit", 8900.00, branch="Branch 012"),
        Txn(
            "C-1042",
            dt.date(2026, 11, 26),
            "wire_out",
            27500.00,
            "Meridian Holdings Ltd",
            memo="Consulting services",
        ),
    ]


def scenario_cash_business(bank: Bank) -> None:
    """ALERT-0002. Same rule fires, but this is a pizzeria's normal takings. Expected: close."""
    rng = random.Random("C-2077")
    bank.customers.append(
        (
            "C-2077",
            "Marco's Pizzeria LLC",
            "business",
            "Restaurant (pizzeria), cash-intensive",
            "US",
            "low",
            "2016-05-02",
            "Daily card settlements $1,500-3,000 from Square; cash deposits of $8,000-9,600 "
            "twice a week from restaurant takings, consistent since account opening; "
            "weekly supplier payments to Sysco.",
        )
    )
    bank.counterparties += [
        ("Square Payments", "business", "US", "Card payment processor.", None),
        ("Sysco Foods", "business", "US", "Food service distributor.", None),
    ]
    for day in _days():
        bank.txns.append(
            Txn("C-2077", day, "ach_in", round(rng.uniform(1500, 3000), 2), "Square Payments")
        )
        if day.weekday() in (0, 3):
            amount = round(rng.uniform(8000, 9600), 2)
            bank.txns.append(Txn("C-2077", day, "cash_deposit", amount, branch="Branch 007"))
        if day.weekday() == 2:
            amount = round(rng.uniform(4000, 7000), 2)
            bank.txns.append(Txn("C-2077", day, "ach_out", amount, "Sysco Foods"))
    bank.prior_cases.append(
        (
            "CASE-2025-0113",
            "C-2077",
            "2025-02-10",
            "CASH_STRUCTURING_5D",
            "closed_false_positive",
            "Cash deposits consistent with documented restaurant takings; "
            "owner provided POS reports.",
        )
    )


def scenario_mule(bank: Bank) -> None:
    """ALERT-0003. Student receives wires from strangers and forwards them abroad. Expected: SAR.

    The counterparty is also paid by another customer, which only a counterparty lookup reveals.
    """
    rng = random.Random("C-3315")
    bank.customers += [
        (
            "C-3315",
            "Priya Nair",
            "individual",
            "Graduate student",
            "US",
            "low",
            "2025-09-01",
            "Monthly ACH about $1,200 from parents; small card spending; no wires expected.",
        ),
        (
            "C-3402",
            "Jonas Weber",
            "individual",
            "Warehouse associate",
            "US",
            "low",
            "2024-01-22",
            "Payroll about $1,900 biweekly from Northside Logistics; no wires expected.",
        ),
    ]
    senders = ["Tomas Reyes", "Alina Petrova", "Kevin O'Brien", "Sun Li"]
    bank.counterparties += [
        ("Raj & Meera Nair", "individual", "US", "Parents of C-3315.", None),
        ("Northside Logistics", "business", "US", "Warehouse operator, employer of C-3402.", None),
        (
            "Baltic Horizon Trading OU",
            "business",
            "EE",
            "Registered in Estonia 2026-06; no website; described as 'general trading'.",
            None,
        ),
        *[(name, "individual", "US", "No relationship with the bank.", None) for name in senders],
    ]
    for day in _days():
        if day.day == 3:
            bank.txns.append(Txn("C-3315", day, "ach_in", 1200.00, "Raj & Meera Nair"))
        if rng.random() < 0.3:
            amount = round(rng.uniform(5, 60), 2)
            bank.txns.append(Txn("C-3315", day, "card_purchase", amount, memo="Card purchase"))
    wire_days = [17, 17, 18, 19]
    wire_amounts = [9800.00, 9500.00, 9900.00, 9200.00]
    for day, sender, amount in zip(wire_days, senders, wire_amounts, strict=True):
        date = dt.date(2026, 11, day)
        bank.txns.append(Txn("C-3315", date, "wire_in", amount, sender, memo="Gift"))
    bank.txns.append(
        Txn(
            "C-3315",
            dt.date(2026, 11, 20),
            "wire_out",
            37200.00,
            "Baltic Horizon Trading OU",
            memo="Invoice 2211",
        )
    )

    _salaried_background(bank, random.Random("C-3402"), "C-3402", "Northside Logistics", 1900, 1100)
    bank.txns.append(
        Txn(
            "C-3402",
            dt.date(2026, 11, 12),
            "wire_out",
            14800.00,
            "Baltic Horizon Trading OU",
            memo="Invoice 2189",
        )
    )


SCENARIOS = [scenario_structuring, scenario_cash_business, scenario_mule]


def build(path: Path = DEFAULT_DB_PATH) -> Bank:
    bank = Bank()
    for scenario in SCENARIOS:
        scenario(bank)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bank.customers)
        conn.executemany("INSERT INTO counterparties VALUES (?, ?, ?, ?, ?)", bank.counterparties)
        conn.executemany("INSERT INTO prior_cases VALUES (?, ?, ?, ?, ?, ?)", bank.prior_cases)
        txns = sorted(bank.txns, key=lambda t: (t.date, t.customer_id))
        conn.executemany(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    f"T{i:06d}",
                    t.customer_id,
                    t.date.isoformat(),
                    t.type,
                    t.amount_cents,
                    t.counterparty,
                    t.branch,
                    t.memo,
                )
                for i, t in enumerate(txns, start=1)
            ],
        )
    conn.close()
    return bank


def main() -> None:
    bank = build()
    print(
        f"Seeded {DEFAULT_DB_PATH}: {len(bank.customers)} customers, "
        f"{len(bank.counterparties)} counterparties, {len(bank.txns)} transactions, "
        f"{len(bank.prior_cases)} prior cases."
    )
