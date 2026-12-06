"""The eval dataset: each alert paired with its answer key from data/answer_keys.json."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DATA_DIR = Path("data")


class KeyFact(BaseModel):
    # Forbid unknown keys: a typo like "amount" would otherwise silently skip the code check.
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact: str
    amount_sets: tuple[tuple[Decimal, ...], ...] = Field(
        default=(),
        description="Passes if every amount of at least one set appears in the summary, "
        "e.g. [['28150.00'], ['9400.00', '9850.00', '8900.00']] for a total or its parts.",
    )
    text: tuple[str | tuple[str, ...], ...] = Field(
        default=(),
        description="Must all appear in the summary. A list entry means any one of its "
        "alternatives, e.g. ['C-3402', 'Jonas Weber'].",
    )

    @property
    def code_checkable(self) -> bool:
        return bool(self.amount_sets or self.text)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    alert_id: str
    alert_text: str
    customer_id: str
    expected_disposition: Literal["recommend_sar", "close"]
    must_look_up: tuple[str, ...]
    key_facts: tuple[KeyFact, ...]


def load_cases(data_dir: Path = DATA_DIR, alert_ids: list[str] | None = None) -> list[Case]:
    """Load every alert that has an answer key, or only the given alert IDs."""
    keys = json.loads((data_dir / "answer_keys.json").read_text())
    unknown = set(alert_ids or ()) - keys.keys()
    if unknown:
        raise ValueError(f"No answer key for {sorted(unknown)}. Known: {sorted(keys)}")

    return [
        Case(
            alert_id=alert_id,
            alert_text=(data_dir / "alerts" / f"{alert_id}.txt").read_text(),
            **keys[alert_id],
        )
        for alert_id in sorted(alert_ids or keys)
    ]
