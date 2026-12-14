"""Langfuse tracing: every graph run, node, model call and tool call, with eval grades as scores.

Off unless the Langfuse keys are set, so tests and machines without Langfuse need nothing.
"""

import hashlib
import hmac
import re
from collections.abc import Callable
from typing import Any

from langfuse.langchain import CallbackHandler
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch

from aml_agent.config import Settings
from langfuse import Langfuse

_CUSTOMER_ID = re.compile(r"\bC-\d+\b")


def customer_id_mask(key: bytes) -> Callable[..., Any]:
    """A Langfuse mask that swaps every customer ID for a stable pseudonym, at any depth.

    C-1042 becomes e.g. CUST-3f9a1c2e: the same customer gets the same token in every trace and
    process, so a trace still reads "CUST-3f9a1c2e paid Meridian Holdings". The token is a keyed
    hash (HMAC), not a plain hash: there are only 10,000 four-digit IDs, so anyone could hash them
    all and reverse a plain SHA-256. Without the key they can't.

    What else in these traces is personal data, and what is masked:
    - Customer IDs: masked. They join the trace to the bank's records, and nothing in debugging
      needs the real ID, only "the same customer as before".
    - Customer names (Dana Whitfield, Jonas Weber): personal data, and NOT masked yet. A regex
      can't find names; it needs the names from the bank database. In production this is the
      next mask to add. Here the customers are fictional.
    - Amounts, dates, branches: kept. They're what we debug (grounding, lost branch numbers), and
      on their own they don't name anyone. Together they can single a person out, so the traces
      still need the same access control and retention as the bank data.
    - Counterparties (Meridian Holdings Ltd, Brightsmile Dental): kept. They're mostly companies,
      and the counterparty is the evidence the agent must follow.
    - Occupation, employer, country: kept for now; they matter to the reasoning. Mask them if
      traces ever leave the bank's own systems.
    """

    def pseudonym(match: re.Match[str]) -> str:
        return "CUST-" + hmac.new(key, match[0].encode(), hashlib.sha256).hexdigest()[:8]

    def mask(*, data: Any, **_: Any) -> Any:
        if isinstance(data, str):
            return _CUSTOMER_ID.sub(pseudonym, data)
        if isinstance(data, dict):
            return {mask(data=k): mask(data=v) for k, v in data.items()}
        # Tuples too: prompts arrive as [("system", ...), ("human", ...)].
        if isinstance(data, list | tuple):
            return [mask(data=item) for item in data]
        return data

    return mask


def span_mask(mask: Callable[..., Any]) -> Callable[..., MaskOtelSpansResult]:
    """The same mask over every text attribute of a span, just before export.

    `mask` alone covers input, output and metadata, but not the rest: the review pause is an
    interrupt, and Langfuse stores its text (the whole recommendation) as the status message.
    """

    def mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
        patches = {}
        for span_id, span in params.spans.items():
            changed = {
                name: masked
                for name, value in span.attributes.items()
                if isinstance(value, str) and (masked := mask(data=value)) != value
            }
            if changed:
                patches[span_id] = OtelSpanPatch(set_attributes=changed)
        return MaskOtelSpansResult(span_patches=patches)

    return mask_spans


def langfuse_client(settings: Settings) -> Langfuse | None:
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    secret_key = settings.langfuse_secret_key.get_secret_value()
    # Langfuse keeps one client per public key; callback handlers find it by that key.
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=secret_key,
        host=settings.langfuse_host,
        # The secret key keys the pseudonyms: it never reaches the traces, and no new setting.
        mask=(mask := customer_id_mask(secret_key.encode())),
        mask_otel_spans=span_mask(mask),
    )


def tracing_handler(settings: Settings) -> CallbackHandler | None:
    """A LangChain callback that sends each graph run to Langfuse as one trace, or None."""
    if langfuse_client(settings) is None:
        return None
    return CallbackHandler(public_key=settings.langfuse_public_key)
