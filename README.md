### 🚀 Complete Tutorial: Parallel Travel Agent with Local Gemma 4

*Note on the model:* We are using **gemma4:e4b**. The "e4b" indicates it is a **Quantized** model—a smaller, highly optimized version of an AI model that has been compressed to fit and run efficiently in regular computer memory without losing much of its reasoning capability.

---

#### Prerequisites

> **⚠️ Python 3.10 or above is required.** The MCP (Model Context Protocol) toolset in Google ADK does not support Python 3.9 or earlier. If you are on macOS and only have Python 3.9, install a newer version first:
>
> ```bash
> brew install python@3.12
> ```
>
> After installation, verify with `python3.12 --version`.

---

#### Step 1: Installation & Workspace Setup

We will use `uv` to handle our virtual environment and dependencies, as it is incredibly fast and keeps your system clean. Open your Terminal and run these commands:

```bash
# 1. Download and install Ollama (the engine that runs your local AI models)
brew install ollama

# 2. Start the Ollama service in the background
brew services start ollama

# 3. Download the quantized gemma 4 e4b model
ollama pull gemma4:e4b

# 4. Navigate to your existing ADK parent folder
cd path/to/your/ADK

# 5. Create a virtual environment using Python 3.10+
uv venv adk_env --python 3.12

# 6. Activate the virtual environment
source adk_env/bin/activate

# 7. Confirm you are running Python 3.10 or above
python --version   # Should print 3.10.x, 3.11.x, 3.12.x, etc.

# 8. Install the ADK, litellm (for Ollama), and web dependencies
#    litellm is required for provider-style model names like "ollama/gemma4:e4b"
uv pip install google-adk litellm python-multipart

# 9. Create your specific agent folder
mkdir local_travel_agent
```

#### Step 2: Generating Your API Keys

To give your local model real-time internet access, we use **MCP** (**Model Context Protocol** — a standardized system that allows AI models to securely connect to external data sources like web search or Google Maps).

**Search — Tavily API (free, no billing required):**
1. Go to [app.tavily.com](https://app.tavily.com/home) and sign up with your email.
2. Your API key appears on the dashboard (it starts with `tvly-`). Copy it. This is your `TAVILY_API_KEY`.
3. Free tier: **1,000 searches/month**, no credit card needed.

**Maps — Google Cloud API:**
1. Go to the [Google Cloud Console](https://console.cloud.google.com/) and create a new project.
2. Navigate to **APIs & Services > Library** and enable the **Places API** and **Directions API**.
3. Go to **APIs & Services > Credentials** and generate an **API Key**. Copy it. This is your `GOOGLE_API_KEY`.

#### Step 3: Project Structure

Ensure your directory structure looks exactly like this. The empty `__init__.py` file is what tells Python to treat your `local_travel_agent` folder as an official module.

```text
ADK/                       <-- Your parent folder (Run your terminal commands from here)
├── adk_env/               <-- Your virtual environment (Python 3.10+)
└── local_travel_agent/    <-- Your agent project folder
    ├── .env               <-- Secrets configuration file
    ├── __init__.py        <-- An empty file 
    └── agent.py           <-- Main application code
```

**Inside the `local_travel_agent` folder, create/edit your `.env` file:**
```text
OLLAMA_API_BASE=http://localhost:11434
GOOGLE_API_KEY=your_google_cloud_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

#### Step 4: Building the Travel Agent (`agent.py`)

This agent uses the **Fan-Out / Gather** pattern from Google ADK:

1. **Fan-Out** — A `ParallelAgent` runs five specialist sub-agents concurrently. Each sub-agent saves its output to a session state key via `output_key`.
2. **Gather** — A synthesis `LlmAgent` reads all the state keys and produces the final itinerary.
3. **Orchestration** — A `SequentialAgent` chains the two steps: parallel research → synthesis.

> **⚠️ Important for local models:** Unlike cloud models (Gemini, GPT), local models like Gemma can "hallucinate" tool names — they invent function names like `function_response` instead of calling real tools. **Always spell out the exact tool function names** in your agent instructions (e.g., `"tavily-search"`, `"maps_search_places"`).

Create `agent.py` inside the `local_travel_agent` folder:

```python
import os
from typing import Any, Dict, Optional

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioServerParameters
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

# ---------------------------------------------------------
# 0. ERROR RECOVERY CALLBACK
#
# Local models often "hallucinate" tool names. ADK raises a
# ValueError which crashes the pipeline. on_tool_error_callback
# intercepts the crash and returns a helpful error message so
# the LLM can retry with the correct tool name.
# ---------------------------------------------------------
def handle_tool_error(
    tool: BaseTool,
    args: Dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> Optional[Dict]:
    """Gracefully handle hallucinated / unknown tool names."""
    error_msg = str(error)
    if "not found" in error_msg.lower():
        return {
            "error": (
                f"Tool '{tool.name}' does not exist. "
                f"Re-read the available tools and call one by its exact name. "
                f"Original error: {error_msg}"
            )
        }
    return {"error": f"Tool error: {error_msg}"}

# ---------------------------------------------------------
# 1. SET UP THE MCP TOOLS
# tavily-mcp — Tavily web search (free, 1000/month, no billing)
# @modelcontextprotocol/server-google-maps — Google Maps API
# ---------------------------------------------------------
search_mcp = MCPToolset(
    connection_params=StdioServerParameters(
        command="npx",
        args=["-y", "tavily-mcp@latest"],
        env={
            "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY"),
        },
    )
)

maps_mcp = MCPToolset(
    connection_params=StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-google-maps"],
        env={
            "GOOGLE_MAPS_API_KEY": os.getenv("GOOGLE_API_KEY"),
        },
    )
)

# ---------------------------------------------------------
# 2. CREATE THE SPECIALIZED SUB-AGENTS
# Each agent gets a specific role, toolset, and an
# output_key so its result is saved to session state.
#
# IMPORTANT: Local models (like Gemma) need explicit tool
# names in their instructions. Without this, they hallucinate
# tool names (e.g. "function_response") causing errors.
#
# The on_tool_error_callback provides a safety net: even if
# the model still hallucinates a name, the error is caught
# gracefully and the model gets a chance to self-correct.
#
# Available search tools: tavily-search, tavily-extract
# Available maps tools:   maps_search_places, maps_place_details,
#   maps_geocode, maps_reverse_geocode, maps_distance_matrix,
#   maps_elevation, maps_directions
# ---------------------------------------------------------
destination_agent = LlmAgent(
    name="Destination_Expert",
    model="ollama/gemma4:e4b",
    instruction="""You are a destination expert.
When the user asks about a destination, call the "tavily-search" tool with a query about
the destination's history and culture. Then summarize the results concisely.
Only use the "tavily-search" tool. Do not invent tool names.""",
    tools=[search_mcp],
    output_key="destination_info",
    on_tool_error_callback=handle_tool_error,
)

weather_agent = LlmAgent(
    name="Weather_Expert",
    model="ollama/gemma4:e4b",
    instruction="""You are a meteorologist.
When the user asks about a destination, call the "tavily-search" tool with a query about
the current weather and seasonal temperatures at that destination.
Then summarize the results concisely.
Only use the "tavily-search" tool. Do not invent tool names.""",
    tools=[search_mcp],
    output_key="weather_info",
    on_tool_error_callback=handle_tool_error,
)

restaurant_agent = LlmAgent(
    name="Restaurant_Expert",
    model="ollama/gemma4:e4b",
    instruction="""You are a foodie and restaurant expert.
When the user asks about a destination, call the "maps_search_places" tool with a query
like "best restaurants in [destination]" to find 3 highly-rated restaurants.
Then summarize the results concisely.
Only use the "maps_search_places" tool. Do not invent tool names.""",
    tools=[maps_mcp],
    output_key="restaurant_info",
    on_tool_error_callback=handle_tool_error,
)

tourist_agent = LlmAgent(
    name="Attractions_Expert",
    model="ollama/gemma4:e4b",
    instruction="""You are a tour guide.
When the user asks about a destination, call the "maps_search_places" tool with a query
like "top tourist attractions in [destination]" to find 3 must-see attractions.
Then summarize the results concisely.
Only use the "maps_search_places" tool. Do not invent tool names.""",
    tools=[maps_mcp],
    output_key="attractions_info",
    on_tool_error_callback=handle_tool_error,
)

hotel_agent = LlmAgent(
    name="Hotel_Expert",
    model="ollama/gemma4:e4b",
    instruction="""You are a hospitality expert.
When the user asks about a destination, call the "maps_search_places" tool with a query
like "best hotels in [destination]" to find 3 highly-rated hotels.
Then summarize the results concisely.
Only use the "maps_search_places" tool. Do not invent tool names.""",
    tools=[maps_mcp],
    output_key="hotel_info",
    on_tool_error_callback=handle_tool_error,
)

# ---------------------------------------------------------
# 3. CREATE THE PARALLEL ORCHESTRATOR
# ParallelAgent runs all sub-agents concurrently.
# Note: ParallelAgent uses 'sub_agents' (not 'agents')
# and does NOT accept an 'instruction' parameter.
# ---------------------------------------------------------
parallel_research = ParallelAgent(
    name="Parallel_Research",
    sub_agents=[destination_agent, weather_agent, restaurant_agent, tourist_agent, hotel_agent],
)

# ---------------------------------------------------------
# 4. CREATE THE SYNTHESIS AGENT
# After parallel research completes, this agent reads
# all the state keys and produces the final itinerary.
# ---------------------------------------------------------
synthesis_agent = LlmAgent(
    name="Travel_Synthesizer",
    model="ollama/gemma4:e4b",
    instruction="""You are the Head Travel Agent. Synthesize the research findings below
into a beautiful, easy-to-read travel itinerary.

**Destination Info:**
{destination_info}

**Weather Info:**
{weather_info}

**Restaurants:**
{restaurant_info}

**Attractions:**
{attractions_info}

**Hotels:**
{hotel_info}
""",
)

# ---------------------------------------------------------
# 5. CHAIN EVERYTHING WITH A SEQUENTIAL AGENT
# SequentialAgent runs: parallel research → synthesis.
# The ADK framework looks for the 'root_agent' variable.
# ---------------------------------------------------------
root_agent = SequentialAgent(
    name="Travel_Orchestrator",
    sub_agents=[parallel_research, synthesis_agent],
)
```

**Key differences from incorrect patterns you may see online:**

| Incorrect ❌ | Correct ✅ | Why |
|---|---|---|
| `from google.adk.tools import McpTool` | `from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioServerParameters` | Full path import with correct class name |
| `McpTool(command=..., args=...)` | `MCPToolset(connection_params=StdioServerParameters(command=..., args=...))` | MCP tools require `StdioServerParameters` wrapper |
| `@google/mcp-search-server` or `@adenot/mcp-google-search` | `tavily-mcp@latest` | Google Custom Search requires billing even for free tier; Tavily gives 1,000 free searches/month with no billing |
| `@google/mcp-maps-server` | `@modelcontextprotocol/server-google-maps` | Use the official MCP server for Google Maps |
| `GOOGLE_SEARCH_ENGINE_ID` / `GOOGLE_SEARCH_CX` | `TAVILY_API_KEY` | The search provider changed to Tavily; only one env var needed |
| `ParallelAgent(agents=[...])` | `ParallelAgent(sub_agents=[...])` | The parameter is named `sub_agents` |
| `ParallelAgent(instruction="...")` | Remove `instruction` | `ParallelAgent` does not accept `instruction`; only `LlmAgent` does |
| `root_agent = ParallelAgent(...)` | `root_agent = SequentialAgent(sub_agents=[ParallelAgent(...), SynthesisLlmAgent(...)])` | ParallelAgent cannot synthesize results; chain it with a synthesis agent |
| Letting tool hallucination crash the app | Use `on_tool_error_callback` | Local LLMs inevitably invent tool names. Using the callback catches the `ValueError` and lets the model self-correct. |

#### Step 5: Testing Your Application

Because your virtual environment and the ADK installation live in the parent `ADK` folder, **you must start the web server from that parent folder.**

```bash
# 1. Make sure you are in the ADK parent folder (not inside local_travel_agent)
cd path/to/your/ADK

# 2. Activate the virtual environment
source adk_env/bin/activate

# 3. Start the web server
adk web
```

Open your browser and navigate to the local URL provided by the terminal (typically `http://localhost:8000`). Select `local_travel_agent` from the dropdown, type in a prompt like "Plan a 3-day trip to Tokyo", and execute it!

#### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `MCP Tool requires Python 3.10 or above` | Virtual environment uses Python 3.9 | Recreate venv with `uv venv adk_env --python 3.12` |
| `cannot import name 'McpToolset'` | Wrong class name | Use `MCPToolset` (uppercase MCP) |
| `Model ollama/... not found` / `require the litellm package` | `litellm` not installed | Run `uv pip install litellm` |
| `npm error 404 Not Found` on `@google/mcp-*` | Fake package names | Use `tavily-mcp@latest` for search and `@modelcontextprotocol/server-google-maps` for maps |
| Google Search API returns `403 PERMISSION_DENIED` | Google Custom Search requires billing even for free tier | Switch to `tavily-mcp@latest` — free tier requires no billing |
| `Tool 'function_response' not found` | Local model hallucinated tool name | Spell out exact tool names in instructions (e.g., `"tavily-search"`, `"maps_search_places"`) |
| `ParallelAgent() got unexpected keyword 'instruction'` | ParallelAgent doesn't accept instruction | Remove `instruction=` from ParallelAgent |
| `ParallelAgent() got unexpected keyword 'agents'` | Wrong parameter name | Use `sub_agents=` instead of `agents=` |