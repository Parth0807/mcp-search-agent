import asyncio
import os
import time  
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from mcp_use import MCPAgent, MCPClient

try:
    from mcp_use.client.connectors.base import BaseConnector
except ImportError:
    from mcp_use.connectors.base import BaseConnector

_original_call_tool = BaseConnector.call_tool
_last_search = 0.0

async def _call_tool_fixed(self, name, arguments=None, *args, **kwargs):
    global _last_search
    if isinstance(arguments, dict):
        # don't send null for optional arguments
        arguments = {k: v for k, v in arguments.items() if v is not None}
        if name == "duckduckgo_web_search":
            arguments.pop("safeSearch", None)          # use server default
            wait = 2.0 - (time.monotonic() - _last_search)
            if wait > 0:
                await asyncio.sleep(wait)               # avoid DDG rate limits
            _last_search = time.monotonic()
    return await _original_call_tool(self, name, arguments, *args, **kwargs)

BaseConnector.call_tool = _call_tool_fixed

async def run_memory_chat():
    # Load environment variables
    load_dotenv()
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

    config_file = "browser_mcp.json"

    print("Initializing chat...")

    # Create MCPClient from configuration dictionary
    client = MCPClient.from_config_file(config_file)


    # Create LLM
    llm = ChatGroq(model="openai/gpt-oss-120b")

    # Create agent with the client
    agent = MCPAgent(
        llm=llm, 
        client=client, 
        max_steps=15, 
        memory_enabled=True,
    )

    print("\n====== Interactive MCP Chat ======")
    print("Type 'exit' or 'quit' to end the conversation.")
    print("Type 'clear' to clear the conversation history.")
    print("==================================\n")

    try:

        while True:
            user_input = input("\nYou: ")

            if user_input.lower() in ["exit", "quit"]:
                print("Ending conversation...")
                break

            if user_input.lower() == "clear":
                agent.clear_conversation_history()
                print("Conversation history cleared.")
                continue

            print("\nAssistant:", end="", flush=True)

            try:
                response = await agent.run(user_input)
                print(response)
            except Exception as e:
                print(f"\nError: {e}")
               
    finally:      
        if client and client.sessions:
            await client.close_all_sessions()
        

    

if __name__ == "__main__":
    asyncio.run(run_memory_chat())