"""The agent's side of MCP: load the bank tools from the server, as tools a sync graph can call."""

import asyncio

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.tools import load_mcp_tools


def mcp_tools(url: str, token: str) -> list[BaseTool]:
    """The server's tools. Each call opens its own short MCP session, sending the token."""
    if not token:
        raise SystemExit("AML_BANK_MCP_TOKEN is not set in .env; the bank server will refuse us.")
    connection = {
        "transport": "streamable_http",
        "url": url,
        "headers": {"Authorization": f"Bearer {token}"},
    }
    return [_sync(tool) for tool in asyncio.run(load_mcp_tools(None, connection=connection))]


def _sync(tool: BaseTool) -> BaseTool:
    """The adapter's tools are async only; our graph runs tools from sync worker threads."""

    def call(**arguments) -> str:
        # MCP returns content blocks; the graders and the summary read tool output as text.
        blocks = asyncio.run(tool.ainvoke(arguments))
        return "\n".join(block["text"] for block in blocks)

    return StructuredTool(
        name=tool.name, description=tool.description, args_schema=tool.args_schema, func=call
    )
