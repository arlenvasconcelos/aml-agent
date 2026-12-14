"""The bank tools as an MCP server, over Streamable HTTP on localhost.

Same tools, same descriptions and schemas as the agent had in process: each LangChain tool is
converted, not rewritten, so there is one definition. Run `aml-bank-mcp`, then point any MCP
client at http://127.0.0.1:8000/mcp.
"""

import sqlite3

from langchain_mcp_adapters.tools import to_fastmcp
from mcp.server.fastmcp import FastMCP

from aml_agent.bank.db import connect
from aml_agent.bank.tools import build_tools


def build_server(conn: sqlite3.Connection, port: int = 8000) -> FastMCP:
    # Localhost only; FastMCP also turns on DNS rebinding protection for a localhost host.
    tools = [to_fastmcp(tool) for tool in build_tools(conn)]
    return FastMCP("aml-bank", tools=tools, host="127.0.0.1", port=port)


def main() -> None:
    build_server(connect()).run("streamable-http")
