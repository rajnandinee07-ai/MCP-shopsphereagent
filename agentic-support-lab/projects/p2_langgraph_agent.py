"""
PROJECT 2 — The same support agent, hand-built as a LangGraph graph.

Why bother when create_agent exists? Because a graph lets you control the loop:
  * custom state      -> step_count, approved_orders live next to the messages
  * custom routing    -> big refunds go to a human-approval node, not straight to tools
  * human-in-the-loop -> interrupt() pauses the graph; Command(resume=...) continues it
  * hard step limit   -> the graph stops itself after MAX_STEPS model calls

Graph:  START -> agent -> (tools | human_approval | END);  tools -> agent;
        human_approval -> tools (approved) or agent (rejected)

Run from the project root:   python -m projects.p2_langgraph_agent
"""
import json
import operator
import time
from typing import Annotated, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command, interrupt

from core import store
from core.tools import (SUPPORT_SYSTEM_PROMPT, calculator, check_inventory, check_refund_eligibility,
                        create_support_ticket, get_order, list_customer_orders, search_policy,
                        suggest_alternatives)
from core.trace import last_turn, summarize

MAX_STEPS = 12


# ------------------------------------------------------------------ state
class SupportState(MessagesState):
    approved_orders: Annotated[list[str], operator.add]   # reducer: lists are appended
    step_count: int


# ------------------------------------------------------------------ a graph-aware tool
@tool
def create_refund(order_id: str, reason: str, state: Annotated[dict, InjectedState]) -> str:
    """Create a refund for an eligible order. Only call after check_refund_eligibility says eligible
    and the customer clearly asked for the refund."""
    # InjectedState: the graph passes its state in; the LLM never sees or sets this argument.
    approved = order_id.strip().upper() in state.get("approved_orders", [])
    return json.dumps(store.create_refund(order_id, reason, approved=approved), ensure_ascii=False)


TOOLS = [get_order, list_customer_orders, check_inventory, suggest_alternatives, search_policy,
         check_refund_eligibility, create_refund, create_support_ticket, calculator]


def build_langgraph_agent(llm):
    llm_with_tools = llm.bind_tools(TOOLS)

    # ---------------- nodes
    def agent(state: SupportState):
        reply = llm_with_tools.invoke([SystemMessage(SUPPORT_SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [reply], "step_count": state.get("step_count", 0) + 1}

    def human_approval(state: SupportState) -> Command[Literal["tools", "agent"]]:
        last = state["messages"][-1]
        call = next(tc for tc in last.tool_calls if tc["name"] == "create_refund")
        oid = call["args"]["order_id"].strip().upper()
        decision = interrupt({            # <- the graph pauses here until a human answers
            "type": "refund_approval",
            "order_id": oid,
            "amount": store.order_amount(oid),
            "reason": call["args"].get("reason", ""),
            "limit": store.REFUND_APPROVAL_LIMIT,
        })
        if decision.get("approved"):
            return Command(goto="tools", update={"approved_orders": [oid]})
        note = decision.get("note") or "Rejected by supervisor."
        rejected = [ToolMessage(content=json.dumps({"error": "Refund rejected by a human supervisor.", "note": note}),
                                tool_call_id=tc["id"], name=tc["name"]) for tc in last.tool_calls]
        return Command(goto="agent", update={"messages": rejected})

    # ---------------- routing
    def route_after_agent(state: SupportState) -> Literal["tools", "human_approval", "__end__"]:
        last = state["messages"][-1]
        if not last.tool_calls or state.get("step_count", 0) >= MAX_STEPS:
            return END
        for tc in last.tool_calls:
            if tc["name"] == "create_refund":
                oid = tc["args"].get("order_id", "").strip().upper()
                amount = store.order_amount(oid) or 0
                if amount > store.REFUND_APPROVAL_LIMIT and oid not in state.get("approved_orders", []):
                    return "human_approval"
        return "tools"

    # ---------------- graph
    g = StateGraph(SupportState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("human_approval", human_approval)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "human_approval", END])
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=InMemorySaver())   # checkpointer = memory + pause/resume


def _finish(app, result, config, t0) -> dict:
    state = app.get_state(config)
    out = summarize(last_turn(state.values["messages"]), agent="agent")
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    out["interrupt"] = result["__interrupt__"][0].value if result.get("__interrupt__") else None
    return out


def ask(app, question: str, thread_id: str = "demo") -> dict:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    t0 = time.perf_counter()
    result = app.invoke({"messages": [HumanMessage(question)], "step_count": 0}, config)
    return _finish(app, result, config, t0)


def resume(app, approved: bool, thread_id: str = "demo", note: str = "") -> dict:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    t0 = time.perf_counter()
    result = app.invoke(Command(resume={"approved": approved, "note": note}), config)
    return _finish(app, result, config, t0)


if __name__ == "__main__":
    from core.llm import default_provider, get_llm
    app = build_langgraph_agent(get_llm(default_provider()))
    r = ask(app, "Please refund ORD-1006, the TV arrived with a cracked screen.", "cli")
    print("AGENT:", r["answer"] or "(paused)")
    if r["interrupt"]:
        print("\n⏸  Graph paused for approval:", r["interrupt"])
        ok = input("Approve refund? [y/N] ").strip().lower() == "y"
        r = resume(app, ok, "cli")
        print("AGENT:", r["answer"])
