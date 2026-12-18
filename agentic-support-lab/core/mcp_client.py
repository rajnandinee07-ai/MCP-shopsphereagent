"""
MCP client side: load the store server's tools into LangChain and use them in an agent.

langchain-mcp-adapters' MultiServerMCPClient launches/connects to MCP servers and
converts every MCP tool into a LangChain tool. Those tools are async, so we call
agents with `ainvoke` and wrap with asyncio.run for Streamlit / scripts.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from core.tools import SUPPORT_SYSTEM_PROMPT
from core.trace import last_turn, summarize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_PATH = os.path.join(ROOT, "mcp_server", "store_server.py")

CONNECTIONS = {
    "shopsphere": {
        "transport": "stdio",            # the client starts the server as a subprocess
        "command": sys.executable,
        "args": [SERVER_PATH],
    },
    # Remote servers work the same way, e.g.:
    # "weather": {"transport": "streamable_http", "url": "http://localhost:8000/mcp"},
}


def client() -> MultiServerMCPClient:
    return MultiServerMCPClient(CONNECTIONS)


async def _list_tools():
    return await client().get_tools()


def list_tools() -> list:
    return asyncio.run(_list_tools())


def describe_tools(tools) -> list[dict]:
    rows = []
    for t in tools:
        schema = t.args_schema if isinstance(t.args_schema, dict) else t.args_schema.model_json_schema()
        rows.append({"tool": t.name, "description": (t.description or "").split("\n")[0],
                     "arguments": ", ".join(schema.get("properties", {}).keys())})
    return rows


async def _call_tool(name: str, args: dict):
    tools = await client().get_tools()
    tool = next(t for t in tools if t.name == name)
    return await tool.ainvoke(args)


def call_tool(name: str, args: dict) -> str:
    result = asyncio.run(_call_tool(name, args))
    if isinstance(result, list):  # content blocks
        result = "\n".join(b.get("text", str(b)) if isinstance(b, dict) else str(b) for b in result)
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


async def _read_resource(uri: str) -> str:
    async with client().session("shopsphere") as session:
        res = await session.read_resource(uri)
        return "\n".join(getattr(c, "text", "") for c in res.contents)


def read_resource(uri: str) -> str:
    return asyncio.run(_read_resource(uri))


async def _ask(llm, question: str) -> dict:
    tools = await client().get_tools()
    agent = create_agent(model=llm, tools=tools, system_prompt=SUPPORT_SYSTEM_PROMPT, name="mcp_agent")
    t0 = time.perf_counter()
    result = await agent.ainvoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 25})
    out = summarize(last_turn(result["messages"]), agent="mcp_agent")
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out


def ask(llm, question: str) -> dict:
    """One-shot question answered by an agent whose tools all come from the MCP server."""
    return asyncio.run(_ask(llm, question))
