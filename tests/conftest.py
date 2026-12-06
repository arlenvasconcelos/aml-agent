import pytest

from aml_agent.bank import seed
from aml_agent.bank.db import connect
from aml_agent.bank.tools import build_tools


@pytest.fixture(scope="session")
def conn(tmp_path_factory):
    path = tmp_path_factory.mktemp("bank") / "bank.db"
    seed.build(path)
    connection = connect(path)
    yield connection
    connection.close()


@pytest.fixture(scope="session")
def tools(conn):
    return {tool.name: tool for tool in build_tools(conn)}
