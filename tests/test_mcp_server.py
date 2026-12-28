"""Tests rapides du serveur : faux retriever, client en mémoire du SDK."""
import pytest
from mcp import Client

import mcp_server


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, k):
        self.calls.append((query, k))
        return [{"id": f"svm-{i:03d}", "source": "svm.rst", "section": "Kernel functions",
                 "text": f"passage {i}", "score": 0.61234} for i in range(k)]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def fake(monkeypatch):
    retriever = FakeRetriever()
    monkeypatch.setattr(mcp_server, "_retriever", retriever)
    return retriever


async def call(**args):
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        return await client.call_tool("search_sklearn_docs", args)


@pytest.mark.anyio
async def test_one_read_only_tool():
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        tools = (await client.list_tools()).tools
    assert [t.name for t in tools] == ["search_sklearn_docs"]
    assert tools[0].annotations.read_only_hint is True
    assert tools[0].input_schema["required"] == ["query"]


@pytest.mark.anyio
async def test_normal_call(fake):
    result = await call(query="kernel functions", k=2)
    assert not result.is_error
    passages = result.structured_content["result"]
    assert passages[0] == {"source": "svm.rst", "section": "Kernel functions", "text": "passage 0", "score": 0.612}
    assert len(passages) == 2
    assert fake.calls == [("kernel functions", 2)]


@pytest.mark.anyio
async def test_default_k(fake):
    await call(query="kernel functions")
    assert fake.calls == [("kernel functions", 5)]


@pytest.mark.anyio
@pytest.mark.parametrize("query", ["", "   \n"])
async def test_empty_query(fake, query):
    result = await call(query=query)
    assert result.is_error
    assert "query is empty" in result.content[0].text
    assert fake.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("k, message", [(0, "greater than or equal to 1"), (11, "less than or equal to 10")])
async def test_k_out_of_range(fake, k, message):
    result = await call(query="kernel functions", k=k)
    assert result.is_error
    assert message in result.content[0].text
    assert fake.calls == []
