"""
ShopSphere — a fictional Indian e-commerce store used as the industry use case.

This module is the "back office": plain Python business logic over in-memory data.
It knows nothing about LLMs. Three different front doors reuse it:
  * core/tools.py            -> LangChain @tool wrappers (used by every agent)
  * mcp_server/store_server.py -> the same functions exposed over MCP
  * tests/smoke_test.py      -> direct checks
"""
from __future__ import annotations

import copy
import itertools
from datetime import date, timedelta

TODAY = date.today()
REFUND_APPROVAL_LIMIT = 10_000  # ₹ — refunds above this need a human supervisor
RETURN_WINDOW_DAYS = 30


def _ago(days: int) -> str:
    return (TODAY - timedelta(days=days)).isoformat()


def _ahead(days: int) -> str:
    return (TODAY + timedelta(days=days)).isoformat()


CUSTOMERS = {
    "C-01": {"name": "Priya Sharma", "tier": "Gold", "city": "Bengaluru"},
    "C-02": {"name": "Arjun Mehta", "tier": "Silver", "city": "Pune"},
    "C-03": {"name": "Meera Iyer", "tier": "Gold", "city": "Chennai"},
}

PRODUCTS = {
    "P-100": {"name": "Noise-cancelling headphones", "price": 4999, "stock": 12, "category": "Audio"},
    "P-200": {"name": "Smartwatch Pro", "price": 8999, "stock": 0, "restock_date": _ahead(6), "category": "Wearables"},
    "P-300": {"name": "Running shoes", "price": 2499, "stock": 40, "category": "Footwear"},
    "P-400": {"name": "Espresso machine", "price": 15999, "stock": 3, "category": "Kitchen"},
    "P-500": {"name": "55-inch 4K TV", "price": 32999, "stock": 5, "category": "TV"},
    "P-600": {"name": "Fitness band", "price": 2999, "stock": 25, "category": "Wearables"},
    "P-700": {"name": "Bluetooth speaker", "price": 3499, "stock": 0, "restock_date": _ahead(10), "category": "Audio"},
}

_BASE_ORDERS = {
    "ORD-1001": {"customer_id": "C-01", "items": [["P-100", 1]], "status": "delivered", "delivered_on": _ago(9), "payment": "UPI"},
    "ORD-1002": {"customer_id": "C-01", "items": [["P-200", 1]], "status": "shipped", "eta": _ahead(2),
                 "courier": "BlueDart", "tracking": "BD7781223", "payment": "Card"},
    "ORD-1003": {"customer_id": "C-02", "items": [["P-300", 2]], "status": "delivered", "delivered_on": _ago(45), "payment": "Card"},
    "ORD-1004": {"customer_id": "C-03", "items": [["P-400", 1]], "status": "processing", "payment": "Net banking"},
    "ORD-1005": {"customer_id": "C-02", "items": [["P-100", 1], ["P-600", 1]], "status": "delivered", "delivered_on": _ago(3), "payment": "UPI"},
    "ORD-1006": {"customer_id": "C-03", "items": [["P-500", 1]], "status": "delivered", "delivered_on": _ago(4), "payment": "Card"},
}

POLICIES = {
    "returns": "Items can be returned within 30 days of delivery if unused and in original packaging. "
               "Damaged or defective items can be returned within 30 days with a photo.",
    "refunds": "Refunds go back to the original payment method: UPI in 2-3 business days, cards and net banking "
               "in 5-7 business days. Refunds above ₹10,000 need approval from a human supervisor.",
    "cancellation": "Orders can be cancelled free of charge until they ship. Cancelled processing orders are refunded in full.",
    "shipping": "Free standard shipping (3-5 days) on orders above ₹999. Express delivery (1-2 days) costs ₹149.",
    "warranty": "Electronics carry a 1-year manufacturer warranty. Gold members get an extra 6 months.",
}

ORDERS: dict = {}
REFUNDS: list = []
TICKETS: list = []
_ids = itertools.count(1)


def reset_data() -> None:
    """Restore the demo data (used by the UI's reset button and before comparisons)."""
    global _ids
    ORDERS.clear()
    ORDERS.update(copy.deepcopy(_BASE_ORDERS))
    REFUNDS.clear()
    TICKETS.clear()
    _ids = itertools.count(1)


reset_data()


# ---------------------------------------------------------------- helpers
def _norm_order(order_id: str) -> str:
    oid = order_id.strip().upper()
    if oid.isdigit():
        oid = f"ORD-{oid}"
    return oid


def order_amount(order_id: str) -> int | None:
    order = ORDERS.get(_norm_order(order_id))
    if not order:
        return None
    return sum(PRODUCTS[pid]["price"] * qty for pid, qty in order["items"])


def _refund_eta(payment: str) -> str:
    return "2-3 business days" if payment == "UPI" else "5-7 business days"


# ---------------------------------------------------------------- business functions
def get_order(order_id: str) -> dict:
    oid = _norm_order(order_id)
    order = ORDERS.get(oid)
    if not order:
        return {"error": f"No order found with id {oid}. Order ids look like ORD-1001."}
    cust = CUSTOMERS[order["customer_id"]]
    out = {
        "order_id": oid,
        "customer": f'{cust["name"]} ({order["customer_id"]}, {cust["tier"]})',
        "status": order["status"],
        "items": [{"product_id": pid, "name": PRODUCTS[pid]["name"], "qty": qty, "unit_price": PRODUCTS[pid]["price"]}
                  for pid, qty in order["items"]],
        "total": order_amount(oid),
        "payment": order["payment"],
    }
    for key in ("delivered_on", "eta", "courier", "tracking"):
        if key in order:
            out[key] = order[key]
    return out


def list_customer_orders(customer_id: str) -> dict:
    cid = customer_id.strip().upper()
    if cid not in CUSTOMERS:
        return {"error": f"No customer {cid}. Customer ids look like C-01."}
    orders = [{"order_id": oid, "status": o["status"], "total": order_amount(oid),
               "items": ", ".join(PRODUCTS[p]["name"] for p, _ in o["items"])}
              for oid, o in ORDERS.items() if o["customer_id"] == cid]
    return {"customer": CUSTOMERS[cid]["name"], "customer_id": cid, "orders": orders}


def check_inventory(query: str) -> dict:
    q = query.strip().lower()
    hits = []
    for pid, p in PRODUCTS.items():
        words = [w for w in q.replace("-", " ").split() if len(w) > 2]
        if q == pid.lower() or q in p["name"].lower() or any(w in p["name"].lower() for w in words):
            item = {"product_id": pid, "name": p["name"], "price": p["price"], "stock": p["stock"],
                    "in_stock": p["stock"] > 0}
            if p["stock"] == 0 and "restock_date" in p:
                item["restock_date"] = p["restock_date"]
            hits.append(item)
    if not hits:
        return {"error": f"No product matches '{query}'.", "catalog": [p["name"] for p in PRODUCTS.values()]}
    return {"results": hits}


def suggest_alternatives(product_id: str) -> dict:
    pid = product_id.strip().upper()
    if pid not in PRODUCTS:
        return {"error": f"Unknown product {pid}"}
    cat = PRODUCTS[pid]["category"]
    alts = [{"product_id": k, "name": v["name"], "price": v["price"], "stock": v["stock"]}
            for k, v in PRODUCTS.items() if v["category"] == cat and k != pid and v["stock"] > 0]
    return {"for": PRODUCTS[pid]["name"], "alternatives": alts}


def search_policy(topic: str) -> dict:
    t = topic.lower()
    matches = {k: v for k, v in POLICIES.items() if k in t or t in k or any(w in v.lower() for w in t.split() if len(w) > 4)}
    if not matches:
        return {"topics": list(POLICIES), "note": f"No policy matched '{topic}'."}
    return {"policies": matches}


def check_refund_eligibility(order_id: str) -> dict:
    oid = _norm_order(order_id)
    order = ORDERS.get(oid)
    if not order:
        return {"error": f"No order found with id {oid}."}
    amount = order_amount(oid)
    base = {"order_id": oid, "refund_amount": amount, "payment": order["payment"],
            "refund_eta": _refund_eta(order["payment"]),
            "needs_human_approval": amount > REFUND_APPROVAL_LIMIT}
    status = order["status"]
    if status in ("refunded", "refund_pending_approval"):
        return {**base, "eligible": False, "reason": f"A refund already exists for this order ({status})."}
    if status == "processing":
        return {**base, "eligible": True, "reason": "Order has not shipped yet, so it can be cancelled for a full refund."}
    if status == "shipped":
        return {**base, "eligible": False, "reason": "Order is in transit. A return can be raised once it is delivered."}
    days = (TODAY - date.fromisoformat(order["delivered_on"])).days
    if days <= RETURN_WINDOW_DAYS:
        return {**base, "eligible": True, "reason": f"Delivered {days} days ago, within the {RETURN_WINDOW_DAYS}-day return window."}
    return {**base, "eligible": False, "reason": f"Delivered {days} days ago, outside the {RETURN_WINDOW_DAYS}-day return window."}


def create_refund(order_id: str, reason: str, approved: bool = False) -> dict:
    """approved=True means a human supervisor already signed off (LangGraph's approval node)."""
    check = check_refund_eligibility(order_id)
    if "error" in check:
        return check
    if not check["eligible"]:
        return {"error": "Refund not created.", "reason": check["reason"]}
    oid = check["order_id"]
    rid = f"RF-{5000 + next(_ids)}"
    if check["needs_human_approval"] and not approved:
        status = "pending_approval"
        ORDERS[oid]["status"] = "refund_pending_approval"
        note = f"Amount is above ₹{REFUND_APPROVAL_LIMIT:,}, so a human supervisor must approve it."
    else:
        status = "processed"
        ORDERS[oid]["status"] = "refunded"
        note = "Approved by supervisor." if approved else "Auto-approved (under the limit)."
    refund = {"refund_id": rid, "order_id": oid, "amount": check["refund_amount"], "status": status,
              "eta": check["refund_eta"], "reason": reason, "note": note}
    REFUNDS.append(refund)
    return refund


def create_support_ticket(summary: str, priority: str = "normal") -> dict:
    tid = f"TK-{8000 + next(_ids)}"
    ticket = {"ticket_id": tid, "summary": summary, "priority": priority, "status": "open"}
    TICKETS.append(ticket)
    return ticket


def calculate(expression: str) -> dict:
    import ast
    import operator as op
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
           ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod}

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        raise ValueError("Only numbers and + - * / ** % are allowed")

    try:
        value = ev(ast.parse(expression.replace(",", ""), mode="eval").body)
        return {"expression": expression, "result": round(value, 4)}
    except Exception as exc:  # returned to the LLM as an observation
        return {"error": str(exc), "expression": expression}
