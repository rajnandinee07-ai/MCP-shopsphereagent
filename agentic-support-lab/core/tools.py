"""
LangChain tools for the ShopSphere use case.

A tool = a Python function + a name + a docstring + typed arguments.
@tool turns the signature and docstring into the JSON schema the LLM sees,
so write the docstring for the model: what it does and when to use it.
"""
import json

from langchain_core.tools import tool

from core import store


def _j(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


@tool
def get_order(order_id: str) -> str:
    """Look up one order by id (e.g. ORD-1002): status, items, total, delivery date or ETA and tracking."""
    return _j(store.get_order(order_id))


@tool
def list_customer_orders(customer_id: str) -> str:
    """List every order of a customer by customer id (e.g. C-01)."""
    return _j(store.list_customer_orders(customer_id))


@tool
def check_inventory(query: str) -> str:
    """Check stock, price and restock date for a product, by product id (P-200) or name (e.g. 'smartwatch')."""
    return _j(store.check_inventory(query))


@tool
def suggest_alternatives(product_id: str) -> str:
    """Suggest in-stock products from the same category as the given product id. Use when an item is out of stock."""
    return _j(store.suggest_alternatives(product_id))


@tool
def search_policy(topic: str) -> str:
    """Search store policies. Topics: returns, refunds, cancellation, shipping, warranty."""
    return _j(store.search_policy(topic))


@tool
def check_refund_eligibility(order_id: str) -> str:
    """Check whether an order can be refunded, how much, how long it takes and whether a human must approve it.
    Always call this before create_refund."""
    return _j(store.check_refund_eligibility(order_id))


@tool
def create_refund(order_id: str, reason: str) -> str:
    """Create a refund for an eligible order. Only call after check_refund_eligibility says eligible
    and the customer clearly asked for the refund."""
    return _j(store.create_refund(order_id, reason))


@tool
def create_support_ticket(summary: str, priority: str = "normal") -> str:
    """Open a ticket for a human support agent when you cannot resolve the issue. priority: low, normal or high."""
    return _j(store.create_support_ticket(summary, priority))


@tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic such as '4999*1.18' or '(8999-500)/3'. Use for any math instead of guessing."""
    return _j(store.calculate(expression))


ORDER_TOOLS = [get_order, list_customer_orders, create_support_ticket]
BILLING_TOOLS = [check_refund_eligibility, create_refund, search_policy, calculator]
PRODUCT_TOOLS = [check_inventory, suggest_alternatives, search_policy]
ALL_TOOLS = [get_order, list_customer_orders, check_inventory, suggest_alternatives, search_policy,
             check_refund_eligibility, create_refund, create_support_ticket, calculator]

SUPPORT_SYSTEM_PROMPT = """You are ShopSphere's customer-support agent for an Indian e-commerce store.
Use the tools to look up real data — never invent order details, prices, stock or policies.
Rules:
- Before creating a refund, call check_refund_eligibility. Only create a refund if the customer asked for one.
- Use the calculator for any arithmetic. Prices are in Indian rupees (₹).
- If you cannot help, open a support ticket.
Answer in a short, friendly way and include the key numbers (amounts, dates, ids)."""
