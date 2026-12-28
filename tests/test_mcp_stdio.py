"""Test réel : le serveur tourne en stdio depuis un autre dossier, avec le vrai modèle (pytest -m slow)."""
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

SERVER = Path(__file__).resolve().parent.parent / "src" / "mcp_server.py"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.slow
@pytest.mark.anyio
async def test_real_server_over_stdio():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], cwd="/tmp")
    async with Client(params) as client:
        assert [t.name for t in (await client.list_tools()).tools] == ["search_sklearn_docs"]
        result = await client.call_tool("search_sklearn_docs", {"query": "scaling data with outliers", "k": 3})
    assert not result.is_error
    passages = result.structured_content["result"]
    assert len(passages) == 3
    assert (passages[0]["source"], passages[0]["section"]) == ("preprocessing.rst", "Scaling data with outliers")
