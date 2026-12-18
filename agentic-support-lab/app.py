"""
ShopSphere Agent Lab — Streamlit app.

  streamlit run app.py

Pages
  🏠 Overview            the use case and how everything fits together
  1 · LangChain agent    single agent with create_agent
  2 · LangGraph agent    same agent as an explicit graph + human approval
  3 · Multi-agent team   supervisor + 3 specialists in LangGraph
  4 · MCP basics         the store as an MCP server; tools discovered over MCP
  5 · Compare            one question through every approach, side by side
"""
import json
import os
import uuid

import pandas as pd
import streamlit as st

from core import mcp_client, store
from core.llm import PROVIDERS, default_provider, get_llm
from core.trace import graph_to_dot
from projects import p1_langchain_agent as p1
from projects import p2_langgraph_agent as p2
from projects import p3_multi_agent as p3

st.set_page_config(page_title="ShopSphere Agent Lab", page_icon="🤖", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg,#0A2342 0%,#0E4D5C 55%,#12915E 100%); color:#F2F9F5;
       padding: 28px 34px; border-radius: 22px; margin-bottom: 18px;}
.hero h1 {color:#F2F9F5; margin:0 0 6px 0; font-size: 2.1rem;}
.hero p {color:#C3DAE8; margin:0; font-size:1.05rem;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:600;
        margin-right:6px; background:#DDF3E8; color:#0B5E3D;}
.badge.blue {background:#DCEBFB; color:#174F96;}
.badge.navy {background:#0A2342; color:#F2F9F5;}
.card {background:white; border:1px solid #D3E7DC; border-radius:16px; padding:16px 18px; height:100%;
       box-shadow:0 6px 18px rgba(10,35,66,.06);}
.card h4 {margin:0 0 6px 0; color:#0A2342;}
.small {color:#3D4F63; font-size:0.92rem;}
.approval {border:2px solid #1F6FD1; background:#EEF5FD; border-radius:16px; padding:14px 18px; margin:8px 0;}
</style>
""", unsafe_allow_html=True)

AGENT_BADGE = {"orders_agent": "", "billing_agent": "blue", "product_agent": "", "supervisor": "navy",
               "responder": "navy", "agent": "", "mcp_agent": "blue"}

SAMPLES = [
    "Where is my order ORD-1002?",
    "Please refund ORD-1001, the headphones stopped working.",
    "Is the smartwatch in stock? Suggest something similar.",
    "Can I return ORD-1003? What is your return policy?",
    "Please refund ORD-1006, the TV arrived with a cracked screen.",
    "Show all orders for customer C-02",
    "What is 8999 plus 18% GST?",
]
MULTI_SAMPLES = [
    "Is the smartwatch in stock? Also where is ORD-1002 and can I return ORD-1003?",
    "Where is ORD-1005, and please refund ORD-1001.",
    "Is the Bluetooth speaker available? What's the warranty policy?",
]

# ------------------------------------------------------------------ sidebar: model settings
with st.sidebar:
    st.markdown("### 🤖 ShopSphere Agent Lab")
    page = st.radio("Go to", ["🏠 Overview", "1 · LangChain agent", "2 · LangGraph agent",
                              "3 · Multi-agent team", "4 · MCP basics", "5 · Compare"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Model**")
    names = list(PROVIDERS)
    provider = st.selectbox("Provider", names, index=names.index(default_provider()),
                            help="'demo' is an offline scripted model: no API key, templated answers.")
    model = st.text_input("Model name", value=PROVIDERS[provider][0], disabled=provider == "demo")
    key_env = PROVIDERS[provider][1]
    if key_env:
        typed = st.text_input(f"{key_env}", type="password", value="",
                              placeholder="already set in .env" if os.getenv(key_env) else "paste your key")
        if typed:
            os.environ[key_env] = typed
        if not os.getenv(key_env):
            st.warning(f"Set {key_env} (here or in .env) to use {provider}.")
    if PROVIDERS[provider][2] and provider not in ("openai",):
        st.caption(f"Needs `pip install {PROVIDERS[provider][2]}`")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1, disabled=provider == "demo")
    st.divider()
    if st.button("♻️ Reset store data & chats", use_container_width=True):
        store.reset_data()
        for k in list(st.session_state):
            if k.startswith(("chat_", "thread_", "built_", "pending_", "cmp_")):
                del st.session_state[k]
        st.rerun()
    st.caption("Demo data: orders ORD-1001…1006, customers C-01…C-03, products P-100…P-700.")


def settings_key() -> str:
    return f"{provider}|{model}|{temperature}"


def built(name: str, builder):
    """Build each agent once per model setting and keep it (and its memory) in the session."""
    k = f"built_{name}_{settings_key()}"
    if k not in st.session_state:
        st.session_state[k] = builder(get_llm(provider, model, temperature))
    return st.session_state[k]


def thread(name: str) -> str:
    return st.session_state.setdefault(f"thread_{name}", uuid.uuid4().hex[:8])


# ------------------------------------------------------------------ shared UI pieces
def render_trace(out: dict, expanded: bool = False):
    head = (f"🔍 Trace · {out.get('llm_calls', 0)} LLM calls · {out.get('tool_calls', 0)} tool calls"
            f" · {out.get('latency_s', 0)} s" + (f" · {out['tokens']} tokens" if out.get("tokens") else ""))
    with st.expander(head, expanded=expanded):
        if not out.get("steps"):
            st.caption("No tools were needed.")
        for s in out.get("steps", []):
            badge = f'<span class="badge {AGENT_BADGE.get(s["agent"], "")}">{s["agent"]}</span>'
            if s["kind"] == "tool_call":
                st.markdown(f'{badge} 🛠️ calls **`{s["name"]}`** `{json.dumps(s["detail"], ensure_ascii=False)}`',
                            unsafe_allow_html=True)
            elif s["kind"] == "route":
                st.markdown(f'{badge} 🧭 routes to **{s["name"]}** — {s["detail"]}', unsafe_allow_html=True)
            else:
                st.markdown(f'{badge} 📦 `{s["name"]}` returned', unsafe_allow_html=True)
                st.code(s["detail"], language="json")


def show_history(key: str):
    for m in st.session_state.setdefault(key, []):
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
            if m.get("agents"):
                st.markdown(" ".join(f'<span class="badge {AGENT_BADGE.get(a, "")}">{a}</span>' for a in m["agents"]),
                            unsafe_allow_html=True)
            st.markdown(m["content"])
            if m.get("trace"):
                render_trace(m["trace"])


def sample_buttons(samples, key: str):
    st.markdown("**Try a sample:**")
    cols = st.columns(2)
    for i, s in enumerate(samples):
        if cols[i % 2].button(s, key=f"{key}_s{i}", use_container_width=True):
            st.session_state[f"pending_{key}"] = s


def take_prompt(key: str, disabled: bool = False):
    typed = st.chat_input("Ask ShopSphere support…", key=f"input_{key}", disabled=disabled)
    return typed or st.session_state.pop(f"pending_{key}", None)


def safe_run(fn, *args):
    try:
        return fn(*args), None
    except Exception as exc:  # show provider/key errors nicely
        return None, exc


def hero(title: str, sub: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


# ================================================================== PAGES
if page == "🏠 Overview":
    hero("🛒 ShopSphere Agent Lab",
         "One industry use case — e-commerce customer support — built four ways: LangChain, LangGraph, "
         "a multi-agent team, and tools served over MCP.")
    c = st.columns(4)
    cards = [
        ("1 · LangChain agent", "create_agent: model + tools + prompt. The ReAct loop in one call."),
        ("2 · LangGraph agent", "Same agent as an explicit graph: custom state, routing, human approval for big refunds."),
        ("3 · Multi-agent team", "A supervisor routes to Orders, Billing and Product specialists, then one reply."),
        ("4 · MCP basics", "The store runs as an MCP server; the agent discovers its tools over the protocol."),
    ]
    for col, (t, d) in zip(c, cards):
        col.markdown(f'<div class="card"><h4>{t}</h4><div class="small">{d}</div></div>', unsafe_allow_html=True)
    st.markdown("#### How the pieces connect")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box, style="rounded,filled", fontname="Helvetica", color="#12915E", fillcolor="#E3F5EC", fontcolor="#0A2342"];
 edge [color="#1F6FD1"];
 user [label="Customer / Streamlit UI", fillcolor="#0A2342", fontcolor="white"];
 p1 [label="1 · LangChain\\ncreate_agent"]; p2 [label="2 · LangGraph\\nStateGraph + approval"];
 p3 [label="3 · Multi-agent\\nsupervisor + 3 specialists"]; mcpagent [label="4 · Agent with\\nMCP tools", fillcolor="#DCEBFB", color="#1F6FD1"];
 tools [label="core/tools.py\\nLangChain @tool"]; server [label="mcp_server/store_server.py\\nFastMCP", fillcolor="#DCEBFB", color="#1F6FD1"];
 store [label="core/store.py\\norders · products · policies · refunds", fillcolor="#FFFFFF"];
 user -> p1; user -> p2; user -> p3; user -> mcpagent;
 p1 -> tools; p2 -> tools; p3 -> tools; mcpagent -> server [label="MCP (stdio)"];
 tools -> store; server -> store;
}""")
    a, b = st.columns(2)
    with a:
        st.markdown("#### The use case")
        st.markdown("""
**ShopSphere** is a fictional Indian online store. Support requests mix several jobs:
- 📦 *Where is my order?* → order lookup, tracking
- 💸 *Refund this, please* → eligibility rules, refunds, **₹10,000+ needs a human**
- 🛍️ *Is it in stock?* → inventory, restock dates, alternatives
- 📜 *What's the policy?* → returns, shipping, warranty

Today this is a human team with hand-offs; here it's one agent — or a team of agents.
""")
    with b:
        st.markdown("#### Demo data")
        st.dataframe(pd.DataFrame([{"order": k, "customer": v["customer_id"], "status": v["status"],
                                    "items": ", ".join(store.PRODUCTS[p]["name"] for p, _ in v["items"]),
                                    "total ₹": store.order_amount(k)} for k, v in store.ORDERS.items()]),
                     hide_index=True, use_container_width=True)
    st.info("No API key? Keep **Provider = demo** in the sidebar: a scripted offline model drives every page. "
            "Pick openai / anthropic / google_genai / groq / ollama for real LLM reasoning.", icon="💡")

# ------------------------------------------------------------------ 1 · LangChain
elif page == "1 · LangChain agent":
    hero("1 · Single agent with LangChain", "create_agent(model, tools, system_prompt) — the fastest way to a working ReAct agent.")
    agent = built("p1", p1.build_langchain_agent)
    left, right = st.columns([3, 2])
    with left:
        show_history("chat_p1")
        sample_buttons(SAMPLES[:6], "p1")
    with right:
        st.markdown("##### The whole agent")
        st.code("""agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,               # 9 @tool functions
    system_prompt=SUPPORT_SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),  # chat memory per thread
)
agent.invoke({"messages": [("user", q)]},
             {"configurable": {"thread_id": "t1"}})""", language="python")
        st.markdown("##### …is a LangGraph graph under the hood")
        st.graphviz_chart(graph_to_dot(agent))
        st.caption("Note: a ₹32,999 refund here is only *queued* by the tool's own rule — the agent can't pause for a human. Compare with page 2.")
    prompt = take_prompt("p1")
    if prompt:
        st.session_state["chat_p1"].append({"role": "user", "content": prompt})
        with st.spinner("Agent is thinking and calling tools…"):
            out, err = safe_run(p1.ask, agent, prompt, thread("p1"))
        st.session_state["chat_p1"].append({"role": "assistant", "content": out["answer"] if out else f"⚠️ {err}",
                                             "trace": out})
        st.rerun()

# ------------------------------------------------------------------ 2 · LangGraph
elif page == "2 · LangGraph agent":
    hero("2 · The same agent, hand-built in LangGraph",
         "Custom state, conditional routing, a step limit and human-in-the-loop approval for refunds above ₹10,000.")
    app = built("p2", p2.build_langgraph_agent)
    left, right = st.columns([3, 2])
    pending = st.session_state.get("pending_p2_approval")
    with left:
        show_history("chat_p2")
        if pending:
            st.markdown(f"""<div class="approval"><b>⏸ Graph paused — supervisor approval needed</b><br>
Refund for <b>{pending['order_id']}</b> of <b>₹{pending['amount']:,}</b> (limit ₹{pending['limit']:,}).<br>
<span class="small">Reason: {pending['reason']}</span></div>""", unsafe_allow_html=True)
            note = st.text_input("Note to the agent (optional)", key="p2_note")
            a, b = st.columns(2)
            decision = None
            if a.button("✅ Approve refund", type="primary", use_container_width=True):
                decision = True
            if b.button("❌ Reject", use_container_width=True):
                decision = False
            if decision is not None:
                with st.spinner("Resuming the graph…"):
                    out, err = safe_run(p2.resume, app, decision, thread("p2"), note)
                del st.session_state["pending_p2_approval"]
                st.session_state["chat_p2"].append({"role": "assistant", "content": (
                    ("✅ *Supervisor approved.* " if decision else "❌ *Supervisor rejected.* ") +
                    (out["answer"] if out else f"⚠️ {err}")), "trace": out})
                st.rerun()
        else:
            sample_buttons([SAMPLES[4], SAMPLES[1], SAMPLES[0], SAMPLES[2]], "p2")
    with right:
        st.markdown("##### The graph you build")
        st.graphviz_chart(graph_to_dot(app))
        st.code("""g = StateGraph(SupportState)       # messages + step_count + approved_orders
g.add_node("agent", agent)
g.add_node("tools", ToolNode(TOOLS))
g.add_node("human_approval", human_approval)  # calls interrupt()
g.add_edge(START, "agent")
g.add_conditional_edges("agent", route_after_agent,
                        ["tools", "human_approval", END])
g.add_edge("tools", "agent")
app = g.compile(checkpointer=InMemorySaver())
# later: app.invoke(Command(resume={"approved": True}), config)""", language="python")
    prompt = take_prompt("p2", disabled=bool(pending))
    if prompt:
        st.session_state["chat_p2"].append({"role": "user", "content": prompt})
        with st.spinner("Running the graph…"):
            out, err = safe_run(p2.ask, app, prompt, thread("p2"))
        if out and out.get("interrupt"):
            st.session_state["pending_p2_approval"] = out["interrupt"]
            st.session_state["chat_p2"].append({"role": "assistant", "trace": out, "content":
                "I checked the order and it's eligible, but this refund is above ₹10,000 — "
                "I've paused and sent it to a supervisor for approval."})
        else:
            st.session_state["chat_p2"].append({"role": "assistant", "content": out["answer"] if out else f"⚠️ {err}",
                                                 "trace": out})
        st.rerun()

# ------------------------------------------------------------------ 3 · Multi-agent
elif page == "3 · Multi-agent team":
    hero("3 · A multi-agent support team",
         "Supervisor → Orders · Billing · Product specialists (each with its own tools) → one customer reply.")
    team = built("p3", p3.build_multi_agent)
    left, right = st.columns([3, 2])
    with left:
        show_history("chat_p3")
        sample_buttons(MULTI_SAMPLES + [SAMPLES[0]], "p3")
    with right:
        st.markdown("##### Team graph")
        st.graphviz_chart(graph_to_dot(team))
        st.markdown("""
| Specialist | Tools |
|---|---|
| 📦 orders_agent | get_order, list_customer_orders, create_support_ticket |
| 💸 billing_agent | check_refund_eligibility, create_refund, search_policy, calculator |
| 🛍️ product_agent | check_inventory, suggest_alternatives, search_policy |
""")
        st.caption("The supervisor uses structured output (a Pydantic `Route`) to choose the next specialist.")
    prompt = take_prompt("p3")
    if prompt:
        st.session_state["chat_p3"].append({"role": "user", "content": prompt})
        with st.spinner("Supervisor is routing to specialists…"):
            out, err = safe_run(p3.ask, team, prompt, thread("p3"))
        st.session_state["chat_p3"].append({"role": "assistant", "content": out["answer"] if out else f"⚠️ {err}",
                                             "trace": out, "agents": out["agents"] if out else []})
        st.rerun()

# ------------------------------------------------------------------ 4 · MCP
elif page == "4 · MCP basics":
    hero("4 · MCP basics — tools over a protocol",
         "The store runs as an MCP server. Any MCP client (Claude Desktop, IDEs, our agent) can discover and call its tools.")
    a, b = st.columns([3, 2])
    with a:
        st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box, style="rounded,filled", fontname="Helvetica", color="#1F6FD1", fillcolor="#DCEBFB", fontcolor="#0A2342"];
 host [label="Host app\\n(Streamlit + LangChain agent)", fillcolor="#0A2342", fontcolor="white"];
 client [label="MCP client\\nMultiServerMCPClient"];
 server [label="MCP server\\nstore_server.py (FastMCP)", fillcolor="#E3F5EC", color="#12915E"];
 t [label="tools\\nget_order, check_inventory…", shape=note]; r [label="resources\\npolicy://{topic}", shape=note]; p [label="prompts\\nrefund_reply", shape=note];
 host -> client; client -> server [label="JSON-RPC over stdio", dir=both]; server -> t; server -> r; server -> p;
}""")
    with b:
        st.markdown("""
**Three ideas to remember**
1. **Server** owns capabilities: *tools* (actions), *resources* (data), *prompts* (templates).
2. **Client** connects (stdio subprocess or HTTP), lists what exists, and calls it.
3. **Adapters** turn MCP tools into LangChain tools, so any agent can use them.
""")
    st.markdown("#### ① Discover tools")
    if st.button("🔌 Connect to the MCP server and list tools", type="primary"):
        with st.spinner("Starting store_server.py over stdio…"):
            tools, err = safe_run(mcp_client.list_tools)
        st.session_state["cmp_mcp_tools"] = mcp_client.describe_tools(tools) if tools else str(err)
    found = st.session_state.get("cmp_mcp_tools")
    if isinstance(found, list):
        st.dataframe(pd.DataFrame(found), hide_index=True, use_container_width=True)
    elif found:
        st.error(found)

    st.markdown("#### ② Call a tool directly (no LLM)")
    defaults = {"get_order": {"order_id": "ORD-1004"}, "list_customer_orders": {"customer_id": "C-01"},
                "check_inventory": {"query": "smartwatch"}, "suggest_alternatives": {"product_id": "P-200"},
                "search_policy": {"topic": "warranty"}, "check_refund_eligibility": {"order_id": "ORD-1006"},
                "calculator": {"expression": "32999*0.82"}}
    c1, c2 = st.columns([1, 2])
    tname = c1.selectbox("Tool", list(defaults))
    targs = c2.text_input("Arguments (JSON)", value=json.dumps(defaults[tname]), key=f"args_{tname}")
    if st.button("▶️ Call tool over MCP"):
        try:
            res, err = safe_run(mcp_client.call_tool, tname, json.loads(targs))
            st.session_state["cmp_mcp_call"] = (tname, res if res else f"⚠️ {err}")
        except json.JSONDecodeError:
            st.session_state["cmp_mcp_call"] = (tname, "⚠️ Arguments must be valid JSON.")
    if "cmp_mcp_call" in st.session_state:
        called, res = st.session_state["cmp_mcp_call"]
        st.caption(f"Result of `{called}` from the MCP server:")
        st.code(res, language="json")

    st.markdown("#### ③ Read a resource")
    uri = st.selectbox("Resource URI", ["policy://returns", "policy://refunds", "policy://warranty", "catalog://products"])
    if st.button("📄 Read resource"):
        res, err = safe_run(mcp_client.read_resource, uri)
        st.session_state["cmp_mcp_res"] = (uri, res if res else f"⚠️ {err}")
    if "cmp_mcp_res" in st.session_state:
        st.caption(f"Contents of `{st.session_state['cmp_mcp_res'][0]}`:")
        st.code(st.session_state["cmp_mcp_res"][1])

    st.markdown("#### ④ Let an agent use the MCP tools")
    show_history("chat_mcp")
    sample_buttons(["Can I return ORD-1003?", "Is the Bluetooth speaker in stock?"], "mcp")
    prompt = take_prompt("mcp")
    if prompt:
        st.session_state["chat_mcp"].append({"role": "user", "content": prompt})
        with st.spinner("Agent is calling tools through MCP…"):
            out, err = safe_run(mcp_client.ask, get_llm(provider, model, temperature), prompt)
        st.session_state["chat_mcp"].append({"role": "assistant", "content": out["answer"] if out else f"⚠️ {err}",
                                              "trace": out})
        st.rerun()
    with st.expander("📜 Server and client code"):
        st.code('''# server: mcp_server/store_server.py
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("ShopSphere Store")

@mcp.tool()
def get_order(order_id: str) -> str:
    """Look up one order by id."""
    return json.dumps(store.get_order(order_id))

mcp.run()   # stdio''', language="python")
        st.code('''# client: core/mcp_client.py
from langchain_mcp_adapters.client import MultiServerMCPClient
client = MultiServerMCPClient({"shopsphere": {
    "transport": "stdio", "command": "python", "args": ["mcp_server/store_server.py"]}})
tools = await client.get_tools()          # MCP tools -> LangChain tools
agent = create_agent(llm, tools)
await agent.ainvoke({"messages": [("user", "Can I return ORD-1003?")]})''', language="python")

# ------------------------------------------------------------------ 5 · Compare
elif page == "5 · Compare":
    hero("5 · Compare: LangChain vs LangGraph vs multi-agent",
         "Send one request through every approach and compare answers, steps, tool calls and latency.")
    q = st.selectbox("Pick a request (or type your own below)", MULTI_SAMPLES + SAMPLES)
    custom = st.text_input("Custom request", placeholder="e.g. Where is ORD-1005 and is the espresso machine in stock?")
    include_mcp = st.checkbox("Also run the agent with MCP tools", value=True)
    question = custom or q
    if st.button("🚀 Run comparison", type="primary"):
        llm = get_llm(provider, model, temperature)
        runs = [("LangChain · single agent", lambda: p1.ask(p1.build_langchain_agent(llm), question, uuid.uuid4().hex)),
                ("LangGraph · single agent", None),
                ("LangGraph · multi-agent team", lambda: p3.ask(p3.build_multi_agent(llm), question, uuid.uuid4().hex))]
        if include_mcp:
            runs.append(("LangChain + MCP tools", lambda: mcp_client.ask(llm, question)))
        rows, answers = [], []
        prog = st.progress(0.0)
        for i, (label, fn) in enumerate(runs):
            store.reset_data()  # same starting data for every approach
            if label.startswith("LangGraph · single"):
                app = p2.build_langgraph_agent(llm)
                tid = uuid.uuid4().hex
                out, err = safe_run(p2.ask, app, question, tid)
                paused = bool(out and out.get("interrupt"))
                if paused:
                    out2, err = safe_run(p2.resume, app, True, tid)
                    if out2:
                        out2["latency_s"] = round(out["latency_s"] + out2["latency_s"], 2)
                        out2["llm_calls"] += out["llm_calls"]
                        out = out2
            else:
                out, err = safe_run(fn)
                paused = False
            prog.progress((i + 1) / len(runs))
            if not out:
                rows.append({"approach": label, "error": str(err)})
                continue
            rows.append({"approach": label, "latency (s)": out["latency_s"], "LLM calls": out["llm_calls"],
                         "tool calls": out["tool_calls"], "tokens": out.get("tokens", 0),
                         "agents": ", ".join(out.get("agents", [])) or "1 agent",
                         "human approval": "paused → auto-approved" if paused else "—"})
            answers.append((label, out))
        st.session_state["cmp_result"] = (question, rows, answers)

    if "cmp_result" in st.session_state:
        question, rows, answers = st.session_state["cmp_result"]
        st.markdown(f"**Request:** {question}")
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True)
        if "tool calls" in df:
            c1, c2 = st.columns(2)
            c1.markdown("**Tool calls**")
            c1.bar_chart(df.set_index("approach")[["tool calls"]], color="#12915E")
            c2.markdown("**LLM calls**")
            c2.bar_chart(df.set_index("approach")[["LLM calls"]], color="#1F6FD1")
        cols = st.columns(len(answers) or 1)
        for col, (label, out) in zip(cols, answers):
            with col:
                st.markdown(f'<div class="card"><h4>{label}</h4></div>', unsafe_allow_html=True)
                st.markdown(out["answer"])
                render_trace(out)

    st.markdown("### When to use which")
    st.dataframe(pd.DataFrame([
        {"": "Mental model", "LangChain (create_agent)": "Prebuilt ReAct loop", "LangGraph (custom graph)": "Your own state machine",
         "Multi-agent (LangGraph)": "Team of specialists + router", "MCP": "Protocol for sharing tools"},
        {"": "Lines of code", "LangChain (create_agent)": "~10", "LangGraph (custom graph)": "~60",
         "Multi-agent (LangGraph)": "~120", "MCP": "server ~10 per tool, client ~5"},
        {"": "Control over flow", "LangChain (create_agent)": "Low–medium (middleware)", "LangGraph (custom graph)": "Full: nodes, edges, routing",
         "Multi-agent (LangGraph)": "Full + per-agent scopes", "MCP": "n/a — it's about tools"},
        {"": "Human-in-the-loop", "LangChain (create_agent)": "Via HumanInTheLoopMiddleware", "LangGraph (custom graph)": "interrupt() anywhere",
         "Multi-agent (LangGraph)": "interrupt() in any node", "MCP": "Up to the client"},
        {"": "Cost / latency", "LangChain (create_agent)": "Lowest", "LangGraph (custom graph)": "Same as LangChain",
         "Multi-agent (LangGraph)": "Higher: router + responder calls", "MCP": "Small process/network overhead"},
        {"": "Best for", "LangChain (create_agent)": "Prototypes, focused tasks", "LangGraph (custom graph)": "Production flows with rules & approvals",
         "Multi-agent (LangGraph)": "Broad domains, many tools, separate teams", "MCP": "Reusing tools across apps & vendors"},
    ]), hide_index=True, use_container_width=True)
