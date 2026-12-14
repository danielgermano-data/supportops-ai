"""Integration with a real MCP subprocess and, when configured, PostgreSQL."""
import asyncio
import os
import sys

import psycopg
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from supportops.paths import ROOT


async def exercise(dsn=None, *, database_test=False):
    env = {"PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    if dsn:
        env["SUPPORTOPS_DEMO_DSN"] = dsn
    command = StdioServerParameters(command=sys.executable, args=["-m", "supportops.mcp_server"], env=env)
    async with stdio_client(command) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        tools = {item.name: item for item in (await client.list_tools()).tools}
        assert set(tools) == {"classify_ticket", "search_knowledge", "queue_summary"}
        assert tools["queue_summary"].inputSchema["required"] == ["status"]
        if database_test:
            for status, counts in (("open", [2, 1, 0]), ("review", [0, 1, 0]), ("closed", [1, 0, 0])):
                result = await client.call_tool("queue_summary", {"status": status})
                assert not result.isError
                assert result.structuredContent == {"status": status, "queues": [
                    {"name": name, "count": count} for name, count in zip(("cards", "payments", "transfers"), counts)
                ]}
            return
        result = await client.call_tool("search_knowledge", {"query": "cobrança duplicada, duas entradas iguais"})
        assert not result.isError and result.structuredContent["documents"][0]["id"] == "RB-03"
        result = await client.call_tool("classify_ticket", {"text": "My card was stolen and I need to block it"})
        assert not result.isError and result.structuredContent["top"][0]["intent"] == "lost_or_stolen_card"
        result = await client.call_tool("classify_ticket", {"text": "zxqv zxqvzxqv"})
        assert result.structuredContent["accepted"] is False
        for tool, args in (("search_knowledge", {}), ("queue_summary", {"status": "unknown"}),
                           ("queue_summary", {"status": "open"})):
            assert (await client.call_tool(tool, args)).isError


def test_mcp_tools_and_unconfigured_database():
    asyncio.run(exercise())


@pytest.mark.skipif(not os.getenv("SUPPORTOPS_TEST_DSN"), reason="requires seeded PostgreSQL demo")
def test_postgres_through_mcp_and_reader_permissions():
    dsn = os.environ["SUPPORTOPS_TEST_DSN"]
    asyncio.run(exercise(dsn, database_test=True))
    with psycopg.connect(dsn) as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("UPDATE supportops_demo.tickets SET status='closed' WHERE false")
