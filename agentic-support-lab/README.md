# 🛒 ShopSphere Agent Lab

One industry use case, **e-commerce customer support**, built four ways and compared in a Streamlit app:

| # | Project | What it teaches | File |
|---|---------|-----------------|------|
| 1 | **LangChain agent** | `create_agent`: model + tools + prompt, the ReAct loop in one call | `projects/p1_langchain_agent.py` |
| 2 | **LangGraph agent** | The same agent as an explicit graph: custom state, conditional routing, step limit, **human-in-the-loop** (`interrupt`) for refunds above ₹10,000 | `projects/p2_langgraph_agent.py` |
| 3 | **Multi-agent team** | A supervisor (structured output) routes to Orders, Billing and Product specialists, and a responder writes one reply | `projects/p3_multi_agent.py` |
| 4 | **MCP basics** | The store as an MCP server (tools, resources, prompts) and an agent that discovers its tools over MCP | `mcp_server/store_server.py`, `core/mcp_client.py` |
| 5 | **Compare** | One request through every approach: answers, LLM calls, tool calls, latency | `app.py` → *5 · Compare* |

ShopSphere is a fictional Indian online store with orders, products, policies and refund rules, all held in memory in `core/store.py`.

![overview](docs/screenshots/0_overview.png)

---

## 1. Run it locally (about 5 minutes)

```bash
# 1. unzip, then inside the folder:
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt

# 2. (optional) add an API key
cp .env.example .env        # Windows: copy .env.example .env
#    edit .env, e.g.  LLM_PROVIDER=openai  and  OPENAI_API_KEY=sk-...

# 3. start the app
streamlit run app.py
```

Then open **http://localhost:8501**.

**No API key?** Leave the provider set to **demo** in the sidebar. A scripted offline model (`core/demo_model.py`) uses the real tool-calling protocol, so every page, graph, trace and MCP call works. Its answers are templated. For real reasoning, pick a provider in the sidebar and paste a key:

| Provider | Default model (editable) | Extra install |
|---|---|---|
| openai | gpt-4o-mini | (included) |
| anthropic | claude-sonnet-4-5 | `pip install langchain-anthropic` |
| google_genai | gemini-2.5-flash | `pip install langchain-google-genai` |
| groq | llama-3.3-70b-versatile | `pip install langchain-groq` |
| ollama (free, local) | llama3.1 | `pip install langchain-ollama`, then `ollama pull llama3.1` |

Model names change often, so if a default name is rejected, type the current one in the sidebar.

## 2. Run each project from the terminal

```bash
python -m tests.smoke_test              # offline check of everything (no key needed)
python -m projects.p1_langchain_agent   # LangChain single agent
python -m projects.p2_langgraph_agent   # LangGraph agent; asks you to approve a ₹32,999 refund
python -m projects.p3_multi_agent       # supervisor + specialists
python mcp_server/store_server.py --http   # MCP server on http://127.0.0.1:8000/mcp
npx @modelcontextprotocol/inspector python mcp_server/store_server.py   # browse it in MCP Inspector
```

The terminal projects use `LLM_PROVIDER` from `.env`, or `demo` when it isn't set.

## 3. Project structure

```
agentic-support-lab/
├── app.py                      Streamlit UI (6 pages)
├── core/
│   ├── store.py                business logic + demo data (orders, products, policies, refunds)
│   ├── tools.py                LangChain @tool wrappers + tool groups per specialist
│   ├── llm.py                  provider picker (init_chat_model) + demo model
│   ├── demo_model.py           offline scripted chat model that speaks tool calling
│   ├── mcp_client.py           MultiServerMCPClient: list/call tools, read resources, MCP agent
│   └── trace.py                messages → trace/metrics, graph → Graphviz
├── projects/
│   ├── p1_langchain_agent.py
│   ├── p2_langgraph_agent.py
│   └── p3_multi_agent.py
├── mcp_server/store_server.py  FastMCP server: 7 tools, 2 resources, 1 prompt
├── tests/smoke_test.py
└── docs/screenshots/           sample UI
```

## 4. Things to try

| Page | Request | What to watch |
|---|---|---|
| 1 · LangChain | *Please refund ORD-1001, the headphones stopped working.* | eligibility check, then refund (₹4,999 is auto-approved) |
| 1 · LangChain | *Please refund ORD-1006, the TV arrived with a cracked screen.* | the refund is only queued as `pending_approval`: the agent can't pause for a human |
| 2 · LangGraph | the same TV request | the **graph pauses**. Approve or reject it in the UI, and the graph resumes from its checkpoint |
| 3 · Multi-agent | *Is the smartwatch in stock? Also where is ORD-1002 and can I return ORD-1003?* | the supervisor routes to all three specialists, then one combined reply |
| 4 · MCP | *Connect & list tools*, then *Call tool* | tools discovered at runtime from a separate process |
| 5 · Compare | any multi-part request | the multi-agent team makes more LLM calls (router + responder) |

## 5. LangChain vs LangGraph vs multi-agent: when to use which

| | LangChain `create_agent` | LangGraph custom graph | Multi-agent (LangGraph) |
|---|---|---|---|
| Mental model | prebuilt ReAct loop | your own state machine | team of specialists + router |
| Code | ~10 lines | ~60 lines | ~120 lines |
| Control | low–medium (middleware) | full: nodes, edges, routing | full + scoped tools per agent |
| Human-in-the-loop | `HumanInTheLoopMiddleware` | `interrupt()` anywhere | `interrupt()` in any node |
| Cost / latency | lowest | same | higher (extra router + responder calls) |
| Best for | prototypes, focused tasks | production flows with rules & approvals | broad domains, many tools, separate owners |

`create_agent` runs on LangGraph, so you can start with it and switch to a custom graph later.
**MCP** works alongside all three: it decides where tools live (a reusable server), not how the agent reasons.

## 6. MCP in 60 seconds

* **Server** (`store_server.py`) exposes *tools* (`@mcp.tool`), *resources* (`@mcp.resource("policy://{topic}")`) and *prompts* (`@mcp.prompt`).
* **Client** (`MultiServerMCPClient`) starts the server over **stdio**, or connects over **streamable HTTP**, and lists its capabilities.
* **Adapter** (`langchain-mcp-adapters`) turns MCP tools into LangChain tools, so `create_agent(llm, tools)` just works.
  These tools are async, so call agents with `ainvoke`.
* Each tool call opens a fresh stdio session, so the MCP server's in-memory data resets between calls. A real server would use a database.

To use the same server in **Claude Desktop**, add this to `claude_desktop_config.json`:

```json
{ "mcpServers": { "shopsphere": { "command": "python", "args": ["/full/path/to/mcp_server/store_server.py"] } } }
```

## 7. Notes

* All data is fictional and in memory. Use **♻️ Reset** in the sidebar to restore it.
* The tool's own business rules enforce the refund limit, and the LangGraph approval node adds a human gate. In production, use both.
* Tool inputs come from the LLM, so treat them as untrusted (see `store.calculate`: AST-based, no `eval`).
