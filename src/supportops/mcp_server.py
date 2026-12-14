"""Read-only MCP tools for the SupportOps portfolio. Launch with python -m supportops.mcp_server."""
import os
from functools import lru_cache
from typing import Annotated, Any, Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from .classifier import predict
from .retrieval import Retriever

server = FastMCP("SupportOps")
Text = Annotated[str, Field(min_length=3, max_length=2000)]
Status = Literal["open", "review", "closed"]


@server.tool()
def classify_ticket(text: Text) -> dict[str, Any]:
    """Classify an English banking ticket. An abstention requires human review."""
    return predict(text)


@lru_cache(maxsize=1)
def knowledge_index() -> Retriever:
    return Retriever()


@server.tool()
def search_knowledge(query: Text) -> dict[str, Any]:
    """Look up illustrative procedures in English or Portuguese with lexical search."""
    return {"documents": knowledge_index().search(query), "retrieval": "lexical"}


@server.tool()
def queue_summary(status: Status) -> dict[str, Any]:
    """Count synthetic tickets in each queue for the requested status, including empty queues."""
    dsn = os.environ.get("SUPPORTOPS_DEMO_DSN")
    if not dsn:
        raise ValueError("Demo queue unavailable. Configure SUPPORTOPS_DEMO_DSN.")
    try:
        with psycopg.connect(dsn, connect_timeout=3, options="-c statement_timeout=3000") as conn:
            conn.read_only = True
            rows = conn.execute(
                """SELECT q.name, COUNT(t.id)
                   FROM supportops_demo.queues AS q
                   LEFT JOIN supportops_demo.tickets AS t
                     ON t.queue_id = q.id AND t.status = %s
                   GROUP BY q.id, q.name ORDER BY q.name""",
                (status,),
            ).fetchall()
    except psycopg.Error:
        raise ValueError("Demo database unavailable. Check database and schema.") from None
    return {"status": status, "queues": [{"name": name, "count": count} for name, count in rows]}


if __name__ == "__main__":
    server.run(transport="stdio")
