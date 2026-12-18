"""Turn a list of LangChain messages into a readable trace + metrics for the UI."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def last_turn(messages: list) -> list:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1:]
    return messages


def summarize(messages: list, agent: str | None = None) -> dict:
    """Steps, LLM calls, tool calls and tokens for the messages of one run."""
    steps, llm_calls, tool_calls, tokens = [], 0, 0, 0
    for m in messages:
        if isinstance(m, AIMessage):
            llm_calls += 1
            usage = getattr(m, "usage_metadata", None) or {}
            tokens += usage.get("total_tokens", 0) or 0
            for tc in m.tool_calls:
                tool_calls += 1
                steps.append({"agent": agent or m.name or "agent", "kind": "tool_call", "name": tc["name"], "detail": tc["args"]})
        elif isinstance(m, ToolMessage):
            content = m.content
            if isinstance(content, list):  # MCP tools return content blocks
                content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
            steps.append({"agent": agent or "tools", "kind": "tool_result", "name": m.name or "tool", "detail": content[:600]})
    final = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls and m.content:
            final = m.content if isinstance(m.content, str) else str(m.content)
            break
    return {"steps": steps, "llm_calls": llm_calls, "tool_calls": tool_calls, "tokens": tokens, "answer": final}


def merge(parts: list[dict]) -> dict:
    out = {"steps": [], "llm_calls": 0, "tool_calls": 0, "tokens": 0}
    for p in parts:
        out["steps"] += p.get("steps", [])
        for k in ("llm_calls", "tool_calls", "tokens"):
            out[k] += p.get(k, 0)
    return out


def graph_to_dot(compiled, title: str = "") -> str:
    """Graphviz DOT for any compiled LangGraph graph (create_agent graphs too)."""
    g = compiled.get_graph()
    lines = ['digraph G {', 'rankdir=TB; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#12915E", fillcolor="#E3F5EC", fontcolor="#0A2342"];',
             'edge [color="#1F6FD1", fontname="Helvetica", fontsize=10];']
    for nid in g.nodes:
        label = nid.replace("__start__", "START").replace("__end__", "END")
        if nid in ("__start__", "__end__"):
            lines.append(f'"{nid}" [label="{label}", shape=oval, fillcolor="#0A2342", fontcolor="white", color="#0A2342"];')
        else:
            lines.append(f'"{nid}" [label="{label}"];')
    for e in g.edges:
        style = 'style=dashed' if e.conditional else ''
        lab = f'label="{e.data}"' if e.data and isinstance(e.data, str) else ''
        attrs = ", ".join(a for a in (style, lab) if a)
        lines.append(f'"{e.source}" -> "{e.target}" [{attrs}];')
    lines.append("}")
    return "\n".join(lines)
