"""
PROJECT 1 — A single support agent with LangChain (create_agent).

LangChain 1.x gives you a ready-made ReAct agent in one call: model + tools +
system prompt. You get the loop (think -> call tool -> observe -> repeat) for free.
Under the hood create_agent builds a LangGraph graph, which is why it accepts a
checkpointer for conversation memory.

Run from the project root:   python -m projects.p1_langchain_agent
"""
from __future__ import annotations

import time

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from core.tools import ALL_TOOLS, SUPPORT_SYSTEM_PROMPT
from core.trace import last_turn, summarize


def build_langchain_agent(llm, tools=None):
    return create_agent(
        model=llm,
        tools=tools or ALL_TOOLS,
        system_prompt=SUPPORT_SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),   # remembers the chat per thread_id
        name="langchain_support_agent",
    )


def ask(agent, question: str, thread_id: str = "demo") -> dict:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
    t0 = time.perf_counter()
    result = agent.invoke({"messages": [HumanMessage(question)]}, config)
    out = summarize(last_turn(result["messages"]), agent="agent")
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    from core.llm import default_provider, get_llm
    agent = build_langchain_agent(get_llm(default_provider()))
    for q in ["Where is my order ORD-1002?", "Please refund ORD-1001, the headphones stopped working."]:
        r = ask(agent, q)
        print(f"\nYOU: {q}\nAGENT: {r['answer']}\n  tools used: {[s['name'] for s in r['steps'] if s['kind']=='tool_call']}")
