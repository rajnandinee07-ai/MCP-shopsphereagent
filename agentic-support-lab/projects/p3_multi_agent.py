"""
PROJECT 3 — A multi-agent support team in LangGraph (supervisor pattern).

Instead of one agent holding every tool, three specialists each own a few tools:
  orders_agent   -> get_order, list_customer_orders, create_support_ticket
  billing_agent  -> check_refund_eligibility, create_refund, search_policy, calculator
  product_agent  -> check_inventory, suggest_alternatives, search_policy

A supervisor reads the conversation and routes to the next specialist (or FINISH).
A responder then writes one customer-facing reply from the specialists' notes.

Graph:  START -> supervisor -> {orders_agent | billing_agent | product_agent} -> supervisor ...
                supervisor -> responder -> END

Run from the project root:   python -m projects.p3_multi_agent
"""
import time
from typing import Annotated, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from core.demo_model import DemoChatModel, intents
from core.tools import BILLING_TOOLS, ORDER_TOOLS, PRODUCT_TOOLS
from core.trace import merge, summarize

AGENTS = {
    "orders_agent": (ORDER_TOOLS, "You are the Orders specialist. Look up orders, customers and shipping status. "
                                  "Report facts briefly for the team; do not handle refunds or stock."),
    "billing_agent": (BILLING_TOOLS, "You are the Billing specialist. Handle refund eligibility, refunds, payment policy "
                                     "and any price arithmetic. Always check eligibility before creating a refund."),
    "product_agent": (PRODUCT_TOOLS, "You are the Product specialist. Check stock, prices, restock dates and suggest "
                                     "in-stock alternatives."),
}
MAX_HOPS = 4


def per_turn(left: list | None, right: list | None) -> list:
    """Reducer: append, but passing None (at the start of each customer turn) clears the list."""
    if right is None:
        return []
    return (left or []) + right


class TeamState(MessagesState):
    handled: Annotated[list[str], per_turn]   # specialists that already reported this turn
    trace: Annotated[list[dict], per_turn]    # per-turn trace for the UI


class Route(BaseModel):
    """Which specialist should act next."""
    next: Literal["orders_agent", "billing_agent", "product_agent", "FINISH"] = Field(
        description="The specialist to call next, or FINISH when the customer's request is fully covered.")
    reason: str = Field(description="One short sentence explaining the choice.")


SUPERVISOR_PROMPT = """You are the supervisor of a ShopSphere support team.
Specialists:
- orders_agent: order lookups, order history, shipping/tracking status
- billing_agent: refunds, refund eligibility, payment/refund policy, price maths (GST etc.)
- product_agent: stock, prices, restock dates, alternatives
Read the customer's latest request and what specialists already reported.
Pick the ONE specialist that should act next, or FINISH when every part of the request is covered.
Never pick a specialist twice for the same request. Already handled: {handled}"""

RESPONDER_PROMPT = """You are ShopSphere's customer-facing voice. Using ONLY the specialists' notes in the
conversation, write one short, friendly reply to the customer's latest message. Keep all ids, amounts and dates."""


def demo_route(question: str, handled: list[str]) -> Route:
    """Keyword router used when the offline demo model is selected."""
    it = intents(question)
    wanted = []
    if it["customer_id"] or (it["order_id"] and (it["status"] or not it["refund"])):
        wanted.append("orders_agent")
    if it["refund"] or it["math"] or ("policy" in it["q"] and not it["stock"]):
        wanted.append("billing_agent")
    if it["stock"]:
        wanted.append("product_agent")
    for name in wanted:
        if name not in handled:
            return Route(next=name, reason=f"Request mentions something {name.split('_')[0]} owns.")
    return Route(next="FINISH", reason="All parts of the request are covered.")


def build_multi_agent(llm):
    is_demo = isinstance(llm, DemoChatModel)
    specialists = {name: create_agent(model=llm, tools=tools, system_prompt=prompt, name=name)
                   for name, (tools, prompt) in AGENTS.items()}
    router = None if is_demo else llm.with_structured_output(Route)

    def latest_question(messages) -> str:
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                return m.content if isinstance(m.content, str) else str(m.content)
        return ""

    def supervisor(state: TeamState) -> Command[Literal["orders_agent", "billing_agent", "product_agent", "responder"]]:
        handled = state.get("handled", [])
        if len(handled) >= MAX_HOPS:
            decision = Route(next="FINISH", reason="Hop limit reached.")
        elif is_demo:
            decision = demo_route(latest_question(state["messages"]), handled)
        else:
            decision = router.invoke([SystemMessage(SUPERVISOR_PROMPT.format(handled=handled or "none"))] + state["messages"])
            if decision.next in handled:
                decision = Route(next="FINISH", reason="Specialist already reported.")
        entry = {"agent": "supervisor", "steps": [{"agent": "supervisor", "kind": "route", "name": decision.next,
                                                   "detail": decision.reason}],
                 "llm_calls": 0 if is_demo else 1, "tool_calls": 0, "tokens": 0}
        goto = "responder" if decision.next == "FINISH" else decision.next
        return Command(goto=goto, update={"trace": [entry]})

    def make_specialist(name):
        agent = specialists[name]

        def run(state: TeamState) -> Command[Literal["supervisor"]]:
            result = agent.invoke({"messages": state["messages"]})
            new = result["messages"][len(state["messages"]):]
            info = summarize(new, agent=name)
            note = AIMessage(content=f"[{name}] {info['answer']}", name=name)
            return Command(goto="supervisor", update={"messages": [note], "handled": [name],
                                                      "trace": [{"agent": name, **info}]})
        return run

    def responder(state: TeamState):
        notes = [m for m in state["messages"] if isinstance(m, AIMessage) and m.name in AGENTS]
        turn_notes = []
        for m in reversed(state["messages"]):
            if isinstance(m, HumanMessage):
                break
            if m in notes:
                turn_notes.insert(0, m)
        if is_demo or not turn_notes:
            text = "\n\n".join(m.content.split("] ", 1)[-1] for m in turn_notes) or \
                   "I can help with orders, refunds and products. Try: *Where is ORD-1002?*"
            reply = AIMessage(content=text, name="responder")
            calls = 0
        else:
            reply = llm.invoke([SystemMessage(RESPONDER_PROMPT)] + state["messages"])
            reply.name = "responder"
            calls = 1
        tokens = (getattr(reply, "usage_metadata", None) or {}).get("total_tokens", 0) or 0
        return {"messages": [reply], "trace": [{"agent": "responder", "steps": [], "llm_calls": calls,
                                                "tool_calls": 0, "tokens": tokens, "answer": reply.content}]}

    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor)
    for name in AGENTS:
        g.add_node(name, make_specialist(name))
    g.add_node("responder", responder)
    g.add_edge(START, "supervisor")
    g.add_edge("responder", END)
    return g.compile(checkpointer=InMemorySaver())


def ask(team, question: str, thread_id: str = "demo") -> dict:
    """Run one customer turn. handled/trace are reset per turn."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    t0 = time.perf_counter()
    result = team.invoke({"messages": [HumanMessage(question)], "handled": None, "trace": None}, config)
    turn_trace = result["trace"]
    out = merge(turn_trace)
    out["answer"] = result["messages"][-1].content
    out["agents"] = [t["agent"] for t in turn_trace if t["agent"] in AGENTS]
    out["notes"] = [{"agent": t["agent"], "answer": t.get("answer", "")} for t in turn_trace if t["agent"] in AGENTS]
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    from core.llm import default_provider, get_llm
    team = build_multi_agent(get_llm(default_provider()))
    q = "Is the smartwatch in stock? Also where is ORD-1002 and can I return ORD-1003?"
    r = ask(team, q)
    print("Agents used:", r["agents"])
    print("REPLY:", r["answer"])
