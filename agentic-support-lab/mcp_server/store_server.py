"""
MCP basics — the ShopSphere store as an MCP server.

MCP (Model Context Protocol) separates WHO HAS the tools (a server) from WHO USES them
(an AI app / agent = the client). Write the server once; any MCP client — Claude Desktop,
Cursor, VS Code, or our LangChain agent via langchain-mcp-adapters — can use it.

A server exposes three kinds of things:
  * tools      -> functions the model can call          (@mcp.tool)
  * resources  -> read-only data the app can load        (@mcp.resource)
  * prompts    -> reusable prompt templates              (@mcp.prompt)

Run it:
  python mcp_server/store_server.py            # stdio (how the Streamlit app launches it)
  python mcp_server/store_server.py --http     # streamable HTTP on http://127.0.0.1:8000/mcp
Inspect it:
  npx @modelcontextprotocol/inspector python mcp_server/store_server.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from core import store  # noqa: E402

mcp = FastMCP("ShopSphere Store")


# ---------------------------------------------------------------- tools
@mcp.tool()
def get_order(order_id: str) -> str:
    """Look up one order by id (e.g. ORD-1002): status, items, total, delivery date or ETA and tracking."""
    return json.dumps(store.get_order(order_id), ensure_ascii=False)


@mcp.tool()
def list_customer_orders(customer_id: str) -> str:
    """List every order of a customer by customer id (e.g. C-01)."""
    return json.dumps(store.list_customer_orders(customer_id), ensure_ascii=False)


@mcp.tool()
def check_inventory(query: str) -> str:
    """Check stock, price and restock date for a product, by product id (P-200) or name (e.g. 'smartwatch')."""
    return json.dumps(store.check_inventory(query), ensure_ascii=False)


@mcp.tool()
def suggest_alternatives(product_id: str) -> str:
    """Suggest in-stock products from the same category as the given product id."""
    return json.dumps(store.suggest_alternatives(product_id), ensure_ascii=False)


@mcp.tool()
def search_policy(topic: str) -> str:
    """Search store policies. Topics: returns, refunds, cancellation, shipping, warranty."""
    return json.dumps(store.search_policy(topic), ensure_ascii=False)


@mcp.tool()
def check_refund_eligibility(order_id: str) -> str:
    """Check whether an order can be refunded, how much and whether a human must approve it."""
    return json.dumps(store.check_refund_eligibility(order_id), ensure_ascii=False)


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate arithmetic such as '4999*1.18'."""
    return json.dumps(store.calculate(expression), ensure_ascii=False)


# ---------------------------------------------------------------- resources
@mcp.resource("policy://{topic}")
def policy(topic: str) -> str:
    """The full text of one store policy (returns, refunds, cancellation, shipping, warranty)."""
    return store.POLICIES.get(topic, f"Unknown topic. Try one of: {', '.join(store.POLICIES)}")


@mcp.resource("catalog://products")
def catalog() -> str:
    """The product catalogue as JSON."""
    return json.dumps(store.PRODUCTS, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- prompts
@mcp.prompt()
def refund_reply(order_id: str) -> str:
    """A template for answering a refund request."""
    return (f"A customer asks for a refund on {order_id}. Check eligibility with the tools, "
            "then reply in two friendly sentences with the amount and timeline.")


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run()  # stdio
