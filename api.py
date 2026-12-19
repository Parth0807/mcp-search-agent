"""
HTTP API for the web search agent.

Search provider (set SEARCH_PROVIDER in .env):
  - "tavily"      (default) Tavily's hosted MCP server over HTTP. Free:
                  works with no key (rate-limited), or put a free key from
                  app.tavily.com in TAVILY_API_KEY for 1,000 searches/month.
  - "duckduckgo"  DuckDuckGo MCP server started locally, over HTTP.
                  Free, no key, but DuckDuckGo often blocks it as a bot.

Run:   uv run python api.py
Chat:  http://127.0.0.1:8000/          (easy-to-read chat page)
Docs:  http://127.0.0.1:8000/docs
"""

import asyncio
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from langchain_groq import ChatGroq
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel

os.environ.setdefault("MCP_USE_ANONYMIZED_TELEMETRY", "false")
from mcp_use import MCPAgent, MCPClient  # noqa: E402

try:
    from mcp_use.client.connectors.base import BaseConnector
except ImportError:  # older mcp-use versions
    from mcp_use.connectors.base import BaseConnector

# Always read the .env next to this file, and let it win over empty
# variables that may already exist in the terminal.
ENV_FILE = Path(__file__).resolve().with_name(".env")
load_dotenv(ENV_FILE, override=True)

# ---------------- settings ----------------
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "tavily").strip().lower()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_MCP_URL = "https://mcp.tavily.com/mcp/"
DDG_PORT = int(os.getenv("DDG_PORT", "8001"))
DDG_URL = f"http://127.0.0.1:{DDG_PORT}/mcp"

MIN_SECONDS_BETWEEN_SEARCHES = 2.0
MAX_SEARCHES_PER_QUESTION = 2      # enforced in code, not just in the prompt
MAX_RESULTS_PER_SEARCH = 3         # fewer results = fewer tokens sent to Groq
MAX_RESULT_CHARS = 3000            # cut long search results to fit Groq's free limit
ALLOWED_TOOLS = {"tavily_search", "search"}  # give the model only the search tool

# filled in at startup from the tools the server actually provides
SEARCH_TOOLS: set[str] = set()

# ---------------- tool-call patch ----------------
# 1) don't send null for optional arguments (MCP servers reject null)
# 2) space out searches to avoid rate limiting
# 3) hard limit on searches per question, so a failing search can't loop
_original_call_tool = BaseConnector.call_tool
_last_search = 0.0
_searches_this_question = 0
_search_lock = asyncio.Lock()


async def _call_tool_fixed(self, name, arguments=None, *args, **kwargs):
    global _last_search, _searches_this_question
    if isinstance(arguments, dict):
        arguments = {k: v for k, v in arguments.items() if v is not None}
    if name in SEARCH_TOOLS:
        if _searches_this_question >= MAX_SEARCHES_PER_QUESTION:
            return CallToolResult(
                content=[TextContent(type="text", text=(
                    "Search limit reached for this question. Do not call any more tools. "
                    "Answer now using only the results you already have; if you have none, "
                    "say that the web search returned no results."))],
                isError=False,
            )
        _searches_this_question += 1
        async with _search_lock:
            wait = MIN_SECONDS_BETWEEN_SEARCHES - (time.monotonic() - _last_search)
            if wait > 0:
                await asyncio.sleep(wait)
            _last_search = time.monotonic()
        if isinstance(arguments, dict):
            arguments["max_results"] = MAX_RESULTS_PER_SEARCH
    result = await _original_call_tool(self, name, arguments, *args, **kwargs)
    for part in result.content:  # keep tool results small
        if getattr(part, "type", None) == "text" and len(part.text) > MAX_RESULT_CHARS:
            part.text = part.text[:MAX_RESULT_CHARS] + "\n...[results shortened]"
    return result


BaseConnector.call_tool = _call_tool_fixed

# ---------------- search servers ----------------
DDG_LAUNCH = (
    "import sys; from duckduckgo_mcp_server.server import main; "
    "sys.argv[0] = 'duckduckgo-mcp-server'; sys.exit(main())"
)


def start_ddg_server() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", DDG_LAUNCH,
         "--transport", "streamable-http", "--port", str(DDG_PORT)],
    )


async def wait_for_ddg(proc: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient() as http:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("DuckDuckGo MCP server exited during startup")
            try:
                await http.get(DDG_URL, timeout=1.0)  # any HTTP answer means it's up
                return
            except httpx.TransportError:
                await asyncio.sleep(0.5)
    raise RuntimeError(f"DuckDuckGo MCP server did not start on {DDG_URL}")


def search_server_config() -> dict:
    if SEARCH_PROVIDER == "tavily":
        if TAVILY_API_KEY:
            headers = {"Authorization": f"Bearer {TAVILY_API_KEY}"}
        else:
            headers = {"X-Tavily-Access-Mode": "keyless"}
        return {"url": TAVILY_MCP_URL, "headers": headers, "timeout": 30}
    if SEARCH_PROVIDER == "duckduckgo":
        return {"url": DDG_URL, "timeout": 30}
    raise RuntimeError(f"Unknown SEARCH_PROVIDER '{SEARCH_PROVIDER}' (use tavily or duckduckgo)")


def build_instructions(tools) -> str:
    lines = []
    for t in tools:
        props = list((t.inputSchema or {}).get("properties", {}).keys())
        required = (t.inputSchema or {}).get("required", [])
        lines.append(f"- `{t.name}`: required {required}; optional "
                     f"{[p for p in props if p not in required]}")
    return (
        "You can only use these tools, with these exact names:\n" + "\n".join(lines) + "\n"
        f"Make at most {MAX_SEARCHES_PER_QUESTION} searches per question. "
        "If a search fails, do not retry; tell the user and answer with what you have. "
        "Never invent listings, prices or links. Only show results returned by the tools, "
        "and include the links you used.\n"
        "Format every answer for easy reading: one short intro sentence, then a numbered "
        "list. For each item: the name in bold, a one-line description, and the link on "
        "its own line as a Markdown link like [View details](https://...). "
        "Do not use tables. Keep the whole answer short."
    )


# ---------------- app ----------------
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("GROQ_API_KEY", "").strip():
        found = list(dotenv_values(ENV_FILE).keys()) if ENV_FILE.exists() else None
        raise RuntimeError(
            f"GROQ_API_KEY is missing. Looked in {ENV_FILE} "
            + (f"(variable names found there: {found})" if found is not None
               else "(file not found)")
            + ". Add a line like GROQ_API_KEY=gsk_... to that file."
        )

    proc = None
    try:
        if SEARCH_PROVIDER == "duckduckgo":
            proc = start_ddg_server()
            await wait_for_ddg(proc)

        client = MCPClient.from_dict({"mcpServers": {SEARCH_PROVIDER: search_server_config()}})
        state["client"] = client
        await client.create_all_sessions()
        all_tools = await client.get_session(SEARCH_PROVIDER).connector.list_tools()
        tools = [t for t in all_tools if t.name in ALLOWED_TOOLS]
        tool_names = [t.name for t in tools]
        blocked = [t.name for t in all_tools if t.name not in ALLOWED_TOOLS]
        SEARCH_TOOLS.update(tool_names)
        print(f"Search provider: {SEARCH_PROVIDER} | tools: {tool_names}")

        agent = MCPAgent(
            llm=ChatGroq(model=GROQ_MODEL, temperature=0),
            client=client,
            max_steps=8,
            memory_enabled=False,  # each question starts fresh (saves tokens)
            disallowed_tools=blocked,
            additional_instructions=build_instructions(tools),
        )
        state.update(agent=agent, lock=asyncio.Lock(), tools=tool_names)
        yield
    finally:
        client = state.get("client")
        if client and client.sessions:
            await client.close_all_sessions()
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


app = FastAPI(title="Web Search Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": GROQ_MODEL,
        "search_provider": SEARCH_PROVIDER,
        "tavily_mode": ("api key" if TAVILY_API_KEY else "keyless")
        if SEARCH_PROVIDER == "tavily" else None,
        "tools": state.get("tools", []),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    global _searches_this_question
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message is empty")

    agent: MCPAgent = state["agent"]
    async with state["lock"]:  # one question at a time (shared memory)
        _searches_this_question = 0
        try:
            try:
                result = await agent.run(req.message)
            except Exception as e:
                if "tool_use_failed" in str(e):  # model produced a bad tool call
                    _searches_this_question = 0
                    result = await agent.run(req.message)  # retry once
                else:
                    raise
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Agent error: {e}")
    return ChatResponse(response=str(result))


@app.get("/ask", response_class=PlainTextResponse)
async def ask(q: str):
    """Quick test from the browser address bar: /ask?q=your question"""
    return (await chat(ChatRequest(message=q))).response


CHAT_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Web Search Agent</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify/dist/purify.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 40px auto;
         padding: 0 16px; color: #1f2328; line-height: 1.55; }
  h1 { font-size: 1.4rem; margin-bottom: 4px; }
  .sub { color: #656d76; margin-top: 0; }
  form { display: flex; gap: 8px; margin: 20px 0; }
  input { flex: 1; padding: 10px 12px; font-size: 1rem; border: 1px solid #d0d7de;
          border-radius: 8px; }
  button { padding: 10px 18px; font-size: 1rem; border: 0; border-radius: 8px;
           background: #1f6feb; color: #fff; cursor: pointer; }
  button:disabled { background: #8c959f; cursor: wait; }
  .q { font-weight: 600; margin-top: 28px; }
  .a { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 8px;
       padding: 4px 18px; margin-top: 8px; }
  .a a { color: #0969da; }
  .err { color: #cf222e; }
</style></head>
<body>
<h1>Web Search Agent</h1>
<p class="sub">Ask a question; the agent searches the web and answers with links.</p>
<form id="f"><input id="m" placeholder="e.g. Find 3 hotels in Sydney CBD" autofocus>
<button id="b">Ask</button></form>
<div id="log"></div>
<script>
const f = document.getElementById('f'), m = document.getElementById('m'),
      b = document.getElementById('b'), log = document.getElementById('log');
f.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = m.value.trim(); if (!text) return;
  const q = document.createElement('div'); q.className = 'q'; q.textContent = text;
  const a = document.createElement('div'); a.className = 'a'; a.innerHTML = '<p>Searching...</p>';
  log.prepend(a); log.prepend(q); b.disabled = true; m.value = '';
  try {
    const r = await fetch('/chat', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({message: text})});
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    a.innerHTML = DOMPurify.sanitize(marked.parse(data.response));
    a.querySelectorAll('a').forEach(l => { l.target = '_blank'; l.rel = 'noopener'; });
  } catch (err) {
    a.innerHTML = ''; const p = document.createElement('p'); p.className = 'err';
    p.textContent = 'Error: ' + err.message; a.appendChild(p);
  } finally { b.disabled = false; m.focus(); }
});
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return CHAT_PAGE


@app.post("/clear")
async def clear():
    state["agent"].clear_conversation_history()
    return {"status": "cleared"}


if __name__ == "__main__":
    uvicorn.run(app, host=API_HOST, port=API_PORT)
