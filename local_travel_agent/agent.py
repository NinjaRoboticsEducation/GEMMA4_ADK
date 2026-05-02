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

