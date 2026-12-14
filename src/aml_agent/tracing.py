"""Langfuse tracing: every graph run, node, model call and tool call, with eval grades as scores.

Off unless the Langfuse keys are set, so tests and machines without Langfuse need nothing.
"""

from langfuse.langchain import CallbackHandler

from aml_agent.config import Settings
from langfuse import Langfuse


def langfuse_client(settings: Settings) -> Langfuse | None:
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    # Langfuse keeps one client per public key; callback handlers find it by that key.
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        host=settings.langfuse_host,
    )


def tracing_handler(settings: Settings) -> CallbackHandler | None:
    """A LangChain callback that sends each graph run to Langfuse as one trace, or None."""
    if langfuse_client(settings) is None:
        return None
    return CallbackHandler(public_key=settings.langfuse_public_key)
