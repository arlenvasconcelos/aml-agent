import sqlite3
from decimal import Decimal
from pathlib import Path

DEFAULT_DB_PATH = Path("data/bank.db")

# Money is stored as integer cents: SQLite has no decimal type, and floats can't represent cents.
SCHEMA = """
CREATE TABLE customers (
    customer_id            TEXT PRIMARY KEY,
    name                   TEXT NOT NULL,
    kind                   TEXT NOT NULL CHECK (kind IN ('individual', 'business')),
    occupation             TEXT NOT NULL,
    country                TEXT NOT NULL,
    risk_rating            TEXT NOT NULL CHECK (risk_rating IN ('low', 'medium', 'high')),
    opened_on              TEXT NOT NULL,
    expected_activity      TEXT NOT NULL
);

CREATE TABLE counterparties (
    name                   TEXT PRIMARY KEY,
    kind                   TEXT NOT NULL CHECK (kind IN ('individual', 'business')),
    country                TEXT NOT NULL,
    notes                  TEXT NOT NULL,
    customer_id            TEXT REFERENCES customers (customer_id)
);

CREATE TABLE transactions (
    txn_id                 TEXT PRIMARY KEY,
    customer_id            TEXT NOT NULL REFERENCES customers (customer_id),
    date                   TEXT NOT NULL,
    type                   TEXT NOT NULL CHECK (type IN (
                               'cash_deposit', 'cash_withdrawal', 'wire_in', 'wire_out',
                               'ach_in', 'ach_out', 'card_purchase')),
    amount_cents           INTEGER NOT NULL CHECK (amount_cents > 0),
    counterparty           TEXT REFERENCES counterparties (name),
    branch                 TEXT,
    memo                   TEXT
);

CREATE TABLE prior_cases (
    case_id                TEXT PRIMARY KEY,
    customer_id            TEXT NOT NULL REFERENCES customers (customer_id),
    opened_on              TEXT NOT NULL,
    rule                   TEXT NOT NULL,
    disposition            TEXT NOT NULL,
    notes                  TEXT NOT NULL
);

CREATE INDEX idx_txn_customer_date ON transactions (customer_id, date);
CREATE INDEX idx_txn_counterparty ON transactions (counterparty);
"""


def connect(path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a read-only connection. Tools never need to write."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run aml-seed` first.")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def cents_to_decimal(cents: int) -> Decimal:
    return (Decimal(cents) / 100).quantize(Decimal("0.01"))
