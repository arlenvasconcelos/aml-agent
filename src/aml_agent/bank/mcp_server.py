"""The bank tools as an MCP server, over Streamable HTTP on localhost.

Same tools, same descriptions and schemas as the agent had in process: each LangChain tool is
converted, not rewritten, so there is one definition. Run `aml-bank-mcp`, then point any MCP
client at http://127.0.0.1:8000/mcp with an `Authorization: Bearer <AML_BANK_MCP_TOKEN>` header.

Every request needs the shared token from .env; without it, or with a wrong one, the answer is
401. The server refuses to start without a token rather than run open.

What one shared token protects against: anyone who doesn't hold it. Another process on this
machine, someone on the network if the server ever listens beyond localhost, a web page poking
at localhost from the browser: none of them can read a customer's profile or transactions.

What it doesn't protect against:
- Who called. Every holder presents the same token, so the server can't tell the agent from the
  eval runner from a script someone copied the token into. Nothing to audit per caller.
- Which customers they may see. The token opens every tool for every customer; there is no link
  between a caller and the alert or case they are working on.
- Revoking one caller. Rotating the token cuts everyone off, and a leak from any one holder
  (a log line, a pasted .env, a trace) exposes all customers until it's rotated.
Fixing those needs a token per caller, carrying who it is and what it may see (scopes per case
or per customer), checked by the tools themselves, not just at the door.
"""

import hmac
import sqlite3
import sys

from langchain_mcp_adapters.tools import to_fastmcp
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP

from aml_agent.bank.db import connect
from aml_agent.bank.tools import build_tools
from aml_agent.config import Settings


class SharedTokenVerifier:
    """Accepts exactly one token: the shared secret."""

    def __init__(self, token: str) -> None:
        self._token = token.encode()

    async def verify_token(self, token: str) -> AccessToken | None:
        # Constant time: `==` stops at the first wrong byte, so timing can leak a prefix.
        if hmac.compare_digest(token.encode(), self._token):
            return AccessToken(token=token, client_id="shared", scopes=[])
        return None


def build_server(conn: sqlite3.Connection, token: str, port: int = 8000) -> FastMCP:
    # Localhost only; FastMCP also turns on DNS rebinding protection for a localhost host.
    tools = [to_fastmcp(tool) for tool in build_tools(conn)]
    return FastMCP(
        "aml-bank",
        tools=tools,
        host="127.0.0.1",
        port=port,
        token_verifier=SharedTokenVerifier(token),
        # No separate authorization server: the token is set up out of band, in .env.
        auth=AuthSettings(issuer_url=f"http://127.0.0.1:{port}", resource_server_url=None),
    )


def main() -> None:
    token = Settings().bank_mcp_token.get_secret_value()
    if not token:
        sys.exit("AML_BANK_MCP_TOKEN is not set in .env; refusing to start without auth.")
    build_server(connect(), token).run("streamable-http")
