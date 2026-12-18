"""
Offline smoke test: runs every project with the scripted demo model (no API key).
Run from the project root:   python -m tests.smoke_test
"""
from core import store
from core.llm import get_llm
from core import mcp_client
from projects import p1_langchain_agent as p1, p2_langgraph_agent as p2, p3_multi_agent as p3


def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    assert cond, msg


def main():
    llm = get_llm("demo")

    print("Project 1 · LangChain create_agent")
    store.reset_data()
    agent = p1.build_langchain_agent(llm)
    r = p1.ask(agent, "Where is my order ORD-1002?", "t1")
    check("BlueDart" in r["answer"], "order status answer mentions courier")
    r = p1.ask(agent, "Please refund ORD-1001, the headphones stopped working.", "t1")
    check(r["tool_calls"] == 2 and "processed" in r["answer"], "refund checked then processed")
    r = p1.ask(agent, "Is the smartwatch in stock?", "t1")
    check("out of stock" in r["answer"] and "Fitness band" in r["answer"], "stock + alternatives")

    print("Project 2 · LangGraph with human approval")
    store.reset_data()
    app = p2.build_langgraph_agent(llm)
    r = p2.ask(app, "Please refund ORD-1006, the TV arrived with a cracked screen.", "t2")
    check(r["interrupt"] and r["interrupt"]["amount"] == 32999, "graph paused for approval of ₹32,999")
    r = p2.resume(app, True, "t2")
    check("processed" in r["answer"], "approved refund processed after resume")
    store.reset_data()
    r = p2.ask(app, "Please refund ORD-1006, damaged.", "t3")
    r = p2.resume(app, False, "t3", note="Need photos first")
    check("rejected" in r["answer"].lower(), "rejected refund reported back")

    print("Project 3 · Multi-agent supervisor")
    store.reset_data()
    team = p3.build_multi_agent(llm)
    r = p3.ask(team, "Is the smartwatch in stock? Also where is ORD-1002 and can I return ORD-1003?", "t4")
    check(set(r["agents"]) == {"orders_agent", "billing_agent", "product_agent"}, f"three specialists used: {r['agents']}")
    r = p3.ask(team, "Where is ORD-1001?", "t4")
    check(r["agents"] == ["orders_agent"], "second turn resets handled list")

    print("MCP · server + client")
    tools = mcp_client.list_tools()
    check(len(tools) == 7, f"{len(tools)} MCP tools discovered")
    out = mcp_client.call_tool("get_order", {"order_id": "ORD-1004"})
    check("Espresso" in out, "direct MCP tool call")
    check("30 days" in mcp_client.read_resource("policy://returns"), "MCP resource read")
    r = mcp_client.ask(llm, "Can I return ORD-1003?")
    check("not eligible" in r["answer"], "agent answered using MCP tools")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
