import socket
import threading
import time

import pytest
import uvicorn

from aml_agent.bank.mcp_client import mcp_tools
from aml_agent.bank.mcp_server import build_server


@pytest.fixture(scope="module")
def remote(conn):
    """The bank tools as the agent gets them: from a real server over Streamable HTTP."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = build_server(conn, port).streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield {tool.name: tool for tool in mcp_tools(f"http://127.0.0.1:{port}/mcp")}
    server.should_exit = True
    thread.join()


def test_the_server_offers_the_same_tools_the_model_saw_before(remote, tools):
    assert remote.keys() == tools.keys()
    for name, tool in tools.items():
        assert remote[name].description == tool.description
        assert remote[name].args_schema == tool.tool_call_schema.model_json_schema()


def test_a_call_over_mcp_returns_the_same_text(remote, tools):
    args = {"customer_id": "C-1042", "start_date": "2026-01-01", "end_date": "2026-12-31"}

    assert remote["search_transactions"].invoke(args) == tools["search_transactions"].invoke(args)


def test_a_tool_error_still_reaches_the_model_as_text(remote):
    result = remote["get_customer_profile"].invoke({"customer_id": "C-9999"})

    assert "No customer with ID 'C-9999'" in result
