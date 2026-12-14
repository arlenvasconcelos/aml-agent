import socket
import threading
import time

import httpx
import pytest
import uvicorn

from aml_agent.bank import mcp_server
from aml_agent.bank.mcp_client import mcp_tools
from aml_agent.bank.mcp_server import build_server

TOKEN = "test-token"


@pytest.fixture(scope="module")
def server_url(conn):
    """The bank tools as the agent gets them: from a real server over Streamable HTTP."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = build_server(conn, TOKEN, port).streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join()


@pytest.fixture(scope="module")
def remote(server_url):
    """The bank tools as the agent gets them, with the right token."""
    return {tool.name: tool for tool in mcp_tools(server_url, TOKEN)}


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


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
ACCEPT = {"Accept": "application/json, text/event-stream"}


def test_no_token_gets_401(server_url):
    response = httpx.post(server_url, json=INITIALIZE, headers=ACCEPT)

    assert response.status_code == 401


def test_a_wrong_token_gets_401(server_url):
    headers = {**ACCEPT, "Authorization": "Bearer not-the-token"}

    assert httpx.post(server_url, json=INITIALIZE, headers=headers).status_code == 401


def test_the_right_token_gets_in(server_url):
    headers = {**ACCEPT, "Authorization": f"Bearer {TOKEN}"}

    assert httpx.post(server_url, json=INITIALIZE, headers=headers).status_code == 200


def test_the_server_refuses_to_start_without_a_token(monkeypatch):
    monkeypatch.setenv("AML_BANK_MCP_TOKEN", "")

    with pytest.raises(SystemExit, match="refusing to start"):
        mcp_server.main()
