"""
DemoChatModel — an offline, scripted stand-in for an LLM.

It lets you run every page of the app with NO API key: it reads the latest user
question, decides which bound tool to call next (one per turn, like a real ReAct
agent), and writes a final answer from the tool results. It is rule-based, so
answers are templated — switch to a real model in the sidebar for natural replies.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from core import store

POLICY_KEYS = {"return": "returns", "refund": "refunds", "cancel": "cancellation",
               "ship": "shipping", "deliver": "shipping", "warrant": "warranty"}


def _has(q: str, words) -> bool:
    return any(w in q for w in words)


def _last_human_index(messages: list[BaseMessage]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return -1


def guess_product(q: str) -> str | None:
    best, score = None, 0
    for pid, p in store.PRODUCTS.items():
        if pid.lower() in q:
            return pid
        words = [w for w in re.findall(r"[a-z0-9]+", p["name"].lower()) if len(w) > 2]
        s = sum(1 for w in words if w in q)
        if s > score:
            best, score = p["name"], s
    return best


def _id_after(q: str, keywords, ids: list[tuple[int, str]]) -> str | None:
    """The first order id that appears after one of the keywords (else the first id)."""
    if not ids:
        return None
    pos = [q.find(k) for k in keywords if k in q]
    if pos:
        start = min(pos)
        after = [oid for i, oid in ids if i > start]
        if after:
            return after[0]
    return ids[0][1]


def intents(q: str) -> dict:
    q = q.lower()
    ids = [(m.start(), f"ORD-{m.group(1)}") for m in re.finditer(r"ord[- ]?(\d{4})", q)]
    cid = re.search(r"\bc-?(\d{2})\b", q)
    refund = _has(q, ["refund", "return", "money back", "cancel"])
    return {
        "q": q,
        "order_id": _id_after(q, ["where", "status", "track", "when", "details"], ids),
        "refund_order_id": _id_after(q, ["refund", "return", "money back", "cancel"], ids),
        "customer_id": f"C-{cid.group(1)}" if cid else None,
        "refund": refund,
        "execute": refund and _has(q, ["please", "process", "issue", "initiate", "go ahead", "want", "do it", "need"]),
        "status": _has(q, ["where", "status", "track", "shipped", "when will", "eta", "details"]),
        "stock": _has(q, ["stock", "available", "availability", "inventory", "buy", "alternative", "similar"]),
        "policy": _has(q, ["policy", "warranty", "shipping", "how long", "window", "rules"]),
        "math": _has(q, ["gst", "calculate", "%", "emi", "split"]),
    }


def plan_next_call(question: str, done: list[tuple[str, dict, dict]], tools: set[str]):
    """Return (tool_name, args) for the next step, or None when it is time to answer."""
    it = intents(question)
    called = {name for name, _, _ in done}
    results = {name: res for name, _, res in done}
    steps: list[tuple[str, dict]] = []

    if it["customer_id"]:
        steps.append(("list_customer_orders", {"customer_id": it["customer_id"]}))
    if it["order_id"] and (it["status"] or not it["refund"]):
        steps.append(("get_order", {"order_id": it["order_id"]}))
    if it["refund_order_id"] and it["refund"]:
        rid = it["refund_order_id"]
        steps.append(("check_refund_eligibility", {"order_id": rid}))
        elig = results.get("check_refund_eligibility", {})
        if it["execute"] and elig.get("eligible"):
            steps.append(("create_refund", {"order_id": rid, "reason": "Customer request: " + question[:80]}))
    if it["stock"]:
        product = guess_product(it["q"]) or question
        steps.append(("check_inventory", {"query": product}))
        inv = results.get("check_inventory", {}).get("results", [])
        out = [r for r in inv if not r.get("in_stock")]
        if out:
            steps.append(("suggest_alternatives", {"product_id": out[0]["product_id"]}))
    if it["policy"] or (it["refund"] and not it["order_id"]):
        topic = next((v for k, v in POLICY_KEYS.items() if k in it["q"]), "returns")
        steps.append(("search_policy", {"topic": topic}))
    if it["math"]:
        nums = [n.replace(",", "") for n in re.findall(r"(?<![\w-])\d[\d,]*(?:\.\d+)?", it["q"])
                if n.replace(",", "") not in {"18", "1001", "1002", "1003", "1004", "1005", "1006"}]
        if nums:
            steps.append(("calculator", {"expression": f"{nums[0]}*1.18"}))

    for name, args in steps:
        if name in tools and name not in called:
            return name, args
    return None


def _money(x) -> str:
    try:
        return f"₹{float(x):,.0f}" if float(x).is_integer() else f"₹{float(x):,.2f}"
    except Exception:
        return str(x)


def describe(name: str, r: dict) -> str:
    if "error" in r:
        return f"⚠️ {r['error']} {r.get('reason', '')}".strip()
    if name == "get_order":
        items = ", ".join(f"{i['name']} ×{i['qty']}" for i in r["items"])
        s = f"**{r['order_id']}** ({items}, {_money(r['total'])}) is **{r['status']}**"
        if r.get("courier"):
            s += f" with {r['courier']}, tracking {r['tracking']}, arriving by {r['eta']}"
        if r.get("delivered_on"):
            s += f" — delivered on {r['delivered_on']}"
        return s + "."
    if name == "list_customer_orders":
        rows = "; ".join(f"{o['order_id']} {o['items']} ({o['status']})" for o in r["orders"])
        return f"{r['customer']} has {len(r['orders'])} orders: {rows}."
    if name == "check_refund_eligibility":
        if r["eligible"]:
            s = f"{r['order_id']} is **eligible** for a refund of {_money(r['refund_amount'])} — {r['reason']}"
            if r["needs_human_approval"]:
                s += " Because it is above ₹10,000, a supervisor must approve it."
            return s
        return f"{r['order_id']} is **not eligible** for a refund: {r['reason']}"
    if name == "create_refund":
        if r["status"] == "processed":
            return f"Refund **{r['refund_id']}** of {_money(r['amount'])} is processed; money reaches you in {r['eta']}."
        return f"Refund **{r['refund_id']}** of {_money(r['amount'])} is **waiting for supervisor approval**. {r['note']}"
    if name == "check_inventory":
        parts = []
        for p in r["results"]:
            if p["in_stock"]:
                parts.append(f"{p['name']} is in stock ({p['stock']} left) at {_money(p['price'])}")
            else:
                parts.append(f"{p['name']} is **out of stock**" + (f", restocking on {p['restock_date']}" if p.get("restock_date") else ""))
        return "; ".join(parts) + "."
    if name == "suggest_alternatives":
        if not r["alternatives"]:
            return "No in-stock alternatives right now."
        alts = ", ".join(f"{a['name']} ({_money(a['price'])})" for a in r["alternatives"])
        return f"In-stock alternatives: {alts}."
    if name == "search_policy":
        if "policies" in r:
            return " ".join(f"_{k.title()}:_ {v}" for k, v in r["policies"].items())
        return r.get("note", "")
    if name == "calculator":
        return f"{r['expression']} = **{_money(r['result'])}** (price incl. 18% GST)."
    if name == "create_support_ticket":
        return f"I opened ticket **{r['ticket_id']}** for our team."
    return json.dumps(r, ensure_ascii=False)


class DemoChatModel(BaseChatModel):
    """Rule-based fake LLM that still speaks the real tool-calling protocol."""

    tool_names: list[str] = []
    persona: str = "agent"

    @property
    def _llm_type(self) -> str:
        return "shopsphere-demo"

    def bind_tools(self, tools, **kwargs: Any):
        names = []
        for t in tools:
            names.append(getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else t.__name__))
        return self.model_copy(update={"tool_names": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        start = _last_human_index(messages)
        question = messages[start].content if start >= 0 else ""
        if isinstance(question, list):
            question = " ".join(p.get("text", "") for p in question if isinstance(p, dict))
        calls: dict[str, tuple[str, dict]] = {}
        done: list[tuple[str, dict, dict]] = []
        for m in messages[start + 1:]:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls:
                    calls[tc["id"]] = (tc["name"], tc["args"])
            elif isinstance(m, ToolMessage) and m.tool_call_id in calls:
                name, args = calls[m.tool_call_id]
                content = m.content
                if isinstance(content, list):  # MCP tools return content blocks
                    content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
                try:
                    res = json.loads(content)
                except Exception:
                    res = {"result": str(content)}
                done.append((name, args, res))

        nxt = plan_next_call(question, done, set(self.tool_names))
        if nxt:
            name, args = nxt
            msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:10]}", "type": "tool_call"}])
        else:
            msg = AIMessage(content=self._answer(question, done))
        msg.usage_metadata = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _answer(self, question: str, done) -> str:
        if not done:
            if self.tool_names:
                return ("I can help with order status, refunds, stock and store policies. "
                        "Try: *Where is ORD-1002?* or *Please refund ORD-1001*.")
            return "Nothing in my area for this request."
        lines = [describe(name, res) for name, _, res in done]
        return "\n\n".join(lines)
