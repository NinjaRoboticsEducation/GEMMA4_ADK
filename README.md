# 🌍 GEMMA4 ADK — Local Travel Agent

> **Multi-Agent Travel Planner** powered by Google ADK + Local Gemma 4 via Ollama

---

## 🗂️ Language / 言語選択 / 語言選擇 / 语言选择

| Language | Link |
|----------|------|
| 🇺🇸 English | [English Version](#-english-version) |
| 🇯🇵 日本語 | [日本語版](#-日本語版) |
| 🇹🇼 繁體中文 | [繁體中文版](#-繁體中文版) |
| 🇨🇳 简体中文 | [简体中文版](#-简体中文版) |

---

# 🇺🇸 English Version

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

[⬆️ Back to Top](#-gemma4-adk--local-travel-agent)

---

# 🇯🇵 日本語版

### 🚀 完全チュートリアル：ローカル Gemma 4 による並列トラベルエージェント

*モデルについて：* **gemma4:e4b** を使用します。「e4b」は**量子化**モデルを意味し、通常のコンピュータメモリで効率的に動作するよう圧縮された、小型で高度に最適化されたAIモデルです。推論能力をほとんど損なうことなく動作します。

---

#### 前提条件

> **⚠️ Python 3.10 以上が必要です。** Google ADK の MCP（Model Context Protocol）ツールセットは Python 3.9 以前をサポートしていません。macOS で Python 3.9 しかない場合は、先に新しいバージョンをインストールしてください：
>
> ```bash
> brew install python@3.12
> ```
>
> インストール後、`python3.12 --version` で確認してください。

---

#### ステップ 1：インストールとワークスペースのセットアップ

`uv` を使って仮想環境と依存関係を管理します。非常に高速で、システムをクリーンに保てます。ターミナルを開いて以下のコマンドを実行してください：

```bash
# 1. Ollama をインストール（ローカルAIモデルを実行するエンジン）
brew install ollama

# 2. Ollama サービスをバックグラウンドで起動
brew services start ollama

# 3. 量子化された gemma 4 e4b モデルをダウンロード
ollama pull gemma4:e4b

# 4. 既存の ADK 親フォルダに移動
cd path/to/your/ADK

# 5. Python 3.10+ で仮想環境を作成
uv venv adk_env --python 3.12

# 6. 仮想環境を有効化
source adk_env/bin/activate

# 7. Python 3.10 以上であることを確認
python --version   # 3.10.x、3.11.x、3.12.x などが表示されるはず

# 8. ADK、litellm（Ollama 用）、Web 依存関係をインストール
#    litellm は "ollama/gemma4:e4b" のようなプロバイダースタイルのモデル名に必要
uv pip install google-adk litellm python-multipart

# 9. エージェント専用フォルダを作成
mkdir local_travel_agent
```

#### ステップ 2：APIキーの生成

ローカルモデルにリアルタイムのインターネットアクセスを提供するために、**MCP**（**Model Context Protocol** — AIモデルがウェブ検索やGoogleマップなどの外部データソースに安全に接続するための標準化されたシステム）を使用します。

**検索 — Tavily API（無料、課金不要）：**
1. [app.tavily.com](https://app.tavily.com/home) にアクセスし、メールでサインアップ。
2. ダッシュボードに表示されるAPIキー（`tvly-` で始まる）をコピー。これが `TAVILY_API_KEY` です。
3. 無料枠：**月1,000回の検索**、クレジットカード不要。

**地図 — Google Cloud API：**
1. [Google Cloud Console](https://console.cloud.google.com/) にアクセスし、新しいプロジェクトを作成。
2. **APIとサービス > ライブラリ** に移動し、**Places API** と **Directions API** を有効化。
3. **APIとサービス > 認証情報** で **APIキー** を生成してコピー。これが `GOOGLE_API_KEY` です。

#### ステップ 3：プロジェクト構成

ディレクトリ構造が以下の通りであることを確認してください。空の `__init__.py` ファイルは、Python に `local_travel_agent` フォルダを正式なモジュールとして認識させるためのものです。

```text
ADK/                       <-- 親フォルダ（ここからターミナルコマンドを実行）
├── adk_env/               <-- 仮想環境（Python 3.10+）
└── local_travel_agent/    <-- エージェントプロジェクトフォルダ
    ├── .env               <-- シークレット設定ファイル
    ├── __init__.py        <-- 空のファイル
    └── agent.py           <-- メインアプリケーションコード
```

**`local_travel_agent` フォルダ内に `.env` ファイルを作成/編集してください：**
```text
OLLAMA_API_BASE=http://localhost:11434
GOOGLE_API_KEY=your_google_cloud_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

#### ステップ 4：トラベルエージェントの構築（`agent.py`）

このエージェントは Google ADK の **Fan-Out / Gather** パターンを使用します：

1. **Fan-Out** — `ParallelAgent` が5つの専門サブエージェントを並行実行。各サブエージェントは `output_key` でセッション状態にその出力を保存します。
2. **Gather** — 合成 `LlmAgent` がすべての状態キーを読み取り、最終的な旅程を生成します。
3. **オーケストレーション** — `SequentialAgent` が2つのステップを連鎖：並列リサーチ → 合成。

> **⚠️ ローカルモデルに関する重要事項：** クラウドモデル（Gemini、GPT）と異なり、Gemma のようなローカルモデルはツール名を「幻覚」することがあります — 実際のツールを呼び出す代わりに `function_response` のような架空の関数名を作り出します。**エージェントの指示には必ず正確なツール関数名を明記してください**（例：`"tavily-search"`、`"maps_search_places"`）。

`local_travel_agent` フォルダ内に `agent.py` を作成してください（コードは英語版を参照）。

**オンラインで見かける誤ったパターンとの主な違い：**

| 誤り ❌ | 正解 ✅ | 理由 |
|---|---|---|
| `from google.adk.tools import McpTool` | `from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioServerParameters` | 正しいクラス名でのフルパスインポート |
| `McpTool(command=..., args=...)` | `MCPToolset(connection_params=StdioServerParameters(command=..., args=...))` | MCPツールには `StdioServerParameters` ラッパーが必要 |
| `@google/mcp-search-server` | `tavily-mcp@latest` | Google Custom Search は無料枠でも課金設定が必要；Tavily は月1,000回無料で課金不要 |
| `@google/mcp-maps-server` | `@modelcontextprotocol/server-google-maps` | Google Maps 用の公式MCPサーバーを使用 |
| `ParallelAgent(agents=[...])` | `ParallelAgent(sub_agents=[...])` | パラメータ名は `sub_agents` |
| `ParallelAgent(instruction="...")` | `instruction` を削除 | `ParallelAgent` は `instruction` を受け付けない |
| ツール幻覚でアプリがクラッシュ | `on_tool_error_callback` を使用 | ローカルLLMは必ずツール名を捏造する。コールバックで `ValueError` をキャッチし、モデルに自己修正の機会を与える |

#### ステップ 5：アプリケーションのテスト

仮想環境とADKインストールは親の `ADK` フォルダにあるため、**Webサーバーはその親フォルダから起動する必要があります。**

```bash
# 1. ADK 親フォルダにいることを確認（local_travel_agent の中ではなく）
cd path/to/your/ADK

# 2. 仮想環境を有効化
source adk_env/bin/activate

# 3. Web サーバーを起動
adk web
```

ブラウザを開き、ターミナルに表示されたローカルURL（通常は `http://localhost:8000`）にアクセスしてください。ドロップダウンから `local_travel_agent` を選択し、「東京への3日間の旅行を計画して」のようなプロンプトを入力して実行してください！

#### トラブルシューティング

| 症状 | 原因 | 解決策 |
|---|---|---|
| `MCP Tool requires Python 3.10 or above` | 仮想環境が Python 3.9 を使用 | `uv venv adk_env --python 3.12` で再作成 |
| `cannot import name 'McpToolset'` | クラス名が間違い | `MCPToolset`（MCPは大文字）を使用 |
| `Model ollama/... not found` | `litellm` 未インストール | `uv pip install litellm` を実行 |
| `npm error 404 Not Found` | 偽のパッケージ名 | 検索には `tavily-mcp@latest`、地図には `@modelcontextprotocol/server-google-maps` を使用 |
| `Tool 'function_response' not found` | ローカルモデルがツール名を幻覚 | 指示に正確なツール名を明記（例：`"tavily-search"`、`"maps_search_places"`） |
| `ParallelAgent() got unexpected keyword 'instruction'` | ParallelAgent は instruction を受け付けない | `instruction=` を削除 |
| `ParallelAgent() got unexpected keyword 'agents'` | パラメータ名が間違い | `agents=` ではなく `sub_agents=` を使用 |

[⬆️ トップに戻る](#-gemma4-adk--local-travel-agent)

---

# 🇹🇼 繁體中文版

### 🚀 完整教學：使用本地 Gemma 4 建立並行旅遊代理

*關於模型：* 我們使用 **gemma4:e4b**。「e4b」表示這是一個**量化**模型——一個經過壓縮的小型、高度最佳化的 AI 模型，可在一般電腦記憶體中高效運行，且幾乎不會損失推理能力。

---

#### 前置需求

> **⚠️ 需要 Python 3.10 或以上版本。** Google ADK 中的 MCP（Model Context Protocol）工具集不支援 Python 3.9 或更早的版本。如果您使用 macOS 且只有 Python 3.9，請先安裝較新的版本：
>
> ```bash
> brew install python@3.12
> ```
>
> 安裝後，使用 `python3.12 --version` 驗證。

---

#### 步驟 1：安裝與工作區設定

我們使用 `uv` 來管理虛擬環境和相依套件，它速度極快且能保持系統乾淨。開啟終端機並執行以下指令：

```bash
# 1. 安裝 Ollama（運行本地 AI 模型的引擎）
brew install ollama

# 2. 在背景啟動 Ollama 服務
brew services start ollama

# 3. 下載量化的 gemma 4 e4b 模型
ollama pull gemma4:e4b

# 4. 切換到現有的 ADK 父資料夾
cd path/to/your/ADK

# 5. 使用 Python 3.10+ 建立虛擬環境
uv venv adk_env --python 3.12

# 6. 啟用虛擬環境
source adk_env/bin/activate

# 7. 確認正在使用 Python 3.10 或以上版本
python --version   # 應顯示 3.10.x、3.11.x、3.12.x 等

# 8. 安裝 ADK、litellm（用於 Ollama）和 Web 相依套件
#    litellm 是供應商風格模型名稱（如 "ollama/gemma4:e4b"）所必需的
uv pip install google-adk litellm python-multipart

# 9. 建立代理專用資料夾
mkdir local_travel_agent
```

#### 步驟 2：產生 API 金鑰

為了讓本地模型能即時存取網路，我們使用 **MCP**（**Model Context Protocol** — 一個標準化系統，允許 AI 模型安全地連接到外部資料來源，例如網頁搜尋或 Google 地圖）。

**搜尋 — Tavily API（免費，無需付費）：**
1. 前往 [app.tavily.com](https://app.tavily.com/home) 並使用電子郵件註冊。
2. 複製儀表板上顯示的 API 金鑰（以 `tvly-` 開頭）。這就是您的 `TAVILY_API_KEY`。
3. 免費方案：**每月 1,000 次搜尋**，無需信用卡。

**地圖 — Google Cloud API：**
1. 前往 [Google Cloud Console](https://console.cloud.google.com/) 並建立新專案。
2. 導航至 **API 和服務 > 程式庫**，啟用 **Places API** 和 **Directions API**。
3. 前往 **API 和服務 > 憑證**，產生 **API 金鑰**並複製。這就是您的 `GOOGLE_API_KEY`。

#### 步驟 3：專案結構

確保您的目錄結構如下所示。空的 `__init__.py` 檔案是讓 Python 將 `local_travel_agent` 資料夾視為正式模組的關鍵。

```text
ADK/                       <-- 父資料夾（從這裡執行終端機指令）
├── adk_env/               <-- 虛擬環境（Python 3.10+）
└── local_travel_agent/    <-- 代理專案資料夾
    ├── .env               <-- 密鑰設定檔
    ├── __init__.py        <-- 空檔案
    └── agent.py           <-- 主應用程式碼
```

**在 `local_travel_agent` 資料夾內建立/編輯 `.env` 檔案：**
```text
OLLAMA_API_BASE=http://localhost:11434
GOOGLE_API_KEY=your_google_cloud_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

#### 步驟 4：建構旅遊代理（`agent.py`）

此代理使用 Google ADK 的 **Fan-Out / Gather** 模式：

1. **Fan-Out** — `ParallelAgent` 並行執行五個專業子代理。每個子代理透過 `output_key` 將其輸出儲存到 session 狀態。
2. **Gather** — 合成 `LlmAgent` 讀取所有狀態金鑰並產生最終行程。
3. **編排** — `SequentialAgent` 串聯兩個步驟：並行研究 → 合成。

> **⚠️ 本地模型重要注意事項：** 與雲端模型（Gemini、GPT）不同，像 Gemma 這樣的本地模型會「幻覺」工具名稱 — 它們會捏造像 `function_response` 這樣的虛假函式名稱，而不是呼叫真實工具。**請務必在代理指令中明確標註正確的工具函式名稱**（例如：`"tavily-search"`、`"maps_search_places"`）。

在 `local_travel_agent` 資料夾內建立 `agent.py`（程式碼請參考英文版）。

**與網路上常見錯誤模式的主要差異：**

| 錯誤 ❌ | 正確 ✅ | 原因 |
|---|---|---|
| `from google.adk.tools import McpTool` | `from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioServerParameters` | 使用正確類別名稱的完整路徑匯入 |
| `McpTool(command=..., args=...)` | `MCPToolset(connection_params=StdioServerParameters(command=..., args=...))` | MCP 工具需要 `StdioServerParameters` 包裝器 |
| `@google/mcp-search-server` | `tavily-mcp@latest` | Google Custom Search 即使免費方案也需付費設定；Tavily 每月 1,000 次免費且無需付費 |
| `@google/mcp-maps-server` | `@modelcontextprotocol/server-google-maps` | 使用官方 MCP 伺服器 |
| `ParallelAgent(agents=[...])` | `ParallelAgent(sub_agents=[...])` | 參數名稱是 `sub_agents` |
| `ParallelAgent(instruction="...")` | 移除 `instruction` | `ParallelAgent` 不接受 `instruction` |
| 工具幻覺導致應用程式崩潰 | 使用 `on_tool_error_callback` | 本地 LLM 必然會捏造工具名稱。回呼可攔截 `ValueError` 並讓模型自我修正 |

#### 步驟 5：測試應用程式

由於虛擬環境和 ADK 安裝位於父 `ADK` 資料夾中，**您必須從該父資料夾啟動 Web 伺服器。**

```bash
# 1. 確保您在 ADK 父資料夾中（不是在 local_travel_agent 裡面）
cd path/to/your/ADK

# 2. 啟用虛擬環境
source adk_env/bin/activate

# 3. 啟動 Web 伺服器
adk web
```

開啟瀏覽器並導航至終端機顯示的本地 URL（通常是 `http://localhost:8000`）。從下拉選單中選擇 `local_travel_agent`，輸入類似「規劃東京3天旅行」的提示詞，然後執行！

#### 疑難排解

| 症狀 | 原因 | 解決方案 |
|---|---|---|
| `MCP Tool requires Python 3.10 or above` | 虛擬環境使用 Python 3.9 | 使用 `uv venv adk_env --python 3.12` 重新建立 |
| `cannot import name 'McpToolset'` | 類別名稱錯誤 | 使用 `MCPToolset`（MCP 大寫） |
| `Model ollama/... not found` | `litellm` 未安裝 | 執行 `uv pip install litellm` |
| `npm error 404 Not Found` | 虛假的套件名稱 | 搜尋使用 `tavily-mcp@latest`，地圖使用 `@modelcontextprotocol/server-google-maps` |
| `Tool 'function_response' not found` | 本地模型幻覺工具名稱 | 在指令中明確標註正確的工具名稱 |
| `ParallelAgent() got unexpected keyword 'instruction'` | ParallelAgent 不接受 instruction | 移除 `instruction=` |
| `ParallelAgent() got unexpected keyword 'agents'` | 參數名稱錯誤 | 使用 `sub_agents=` 而非 `agents=` |

[⬆️ 回到頂部](#-gemma4-adk--local-travel-agent)

---

# 🇨🇳 简体中文版

### 🚀 完整教程：使用本地 Gemma 4 构建并行旅游代理

*关于模型：* 我们使用 **gemma4:e4b**。"e4b"表示这是一个**量化**模型——一个经过压缩的小型、高度优化的 AI 模型，可在普通计算机内存中高效运行，且几乎不会损失推理能力。

---

#### 前置要求

> **⚠️ 需要 Python 3.10 或以上版本。** Google ADK 中的 MCP（Model Context Protocol）工具集不支持 Python 3.9 或更早的版本。如果您使用 macOS 且只有 Python 3.9，请先安装较新的版本：
>
> ```bash
> brew install python@3.12
> ```
>
> 安装后，使用 `python3.12 --version` 验证。

---

#### 步骤 1：安装与工作区设置

我们使用 `uv` 来管理虚拟环境和依赖包，它速度极快且能保持系统干净。打开终端并运行以下命令：

```bash
# 1. 安装 Ollama（运行本地 AI 模型的引擎）
brew install ollama

# 2. 在后台启动 Ollama 服务
brew services start ollama

# 3. 下载量化的 gemma 4 e4b 模型
ollama pull gemma4:e4b

# 4. 切换到现有的 ADK 父文件夹
cd path/to/your/ADK

# 5. 使用 Python 3.10+ 创建虚拟环境
uv venv adk_env --python 3.12

# 6. 激活虚拟环境
source adk_env/bin/activate

# 7. 确认正在使用 Python 3.10 或以上版本
python --version   # 应显示 3.10.x、3.11.x、3.12.x 等

# 8. 安装 ADK、litellm（用于 Ollama）和 Web 依赖包
#    litellm 是供应商风格模型名称（如 "ollama/gemma4:e4b"）所必需的
uv pip install google-adk litellm python-multipart

# 9. 创建代理专用文件夹
mkdir local_travel_agent
```

#### 步骤 2：生成 API 密钥

为了让本地模型能实时访问网络，我们使用 **MCP**（**Model Context Protocol** — 一个标准化系统，允许 AI 模型安全地连接到外部数据源，例如网页搜索或 Google 地图）。

**搜索 — Tavily API（免费，无需付费）：**
1. 前往 [app.tavily.com](https://app.tavily.com/home) 并使用电子邮件注册。
2. 复制仪表板上显示的 API 密钥（以 `tvly-` 开头）。这就是您的 `TAVILY_API_KEY`。
3. 免费方案：**每月 1,000 次搜索**，无需信用卡。

**地图 — Google Cloud API：**
1. 前往 [Google Cloud Console](https://console.cloud.google.com/) 并创建新项目。
2. 导航至 **API 和服务 > 库**，启用 **Places API** 和 **Directions API**。
3. 前往 **API 和服务 > 凭据**，生成 **API 密钥**并复制。这就是您的 `GOOGLE_API_KEY`。

#### 步骤 3：项目结构

确保您的目录结构如下所示。空的 `__init__.py` 文件是让 Python 将 `local_travel_agent` 文件夹视为正式模块的关键。

```text
ADK/                       <-- 父文件夹（从这里运行终端命令）
├── adk_env/               <-- 虚拟环境（Python 3.10+）
└── local_travel_agent/    <-- 代理项目文件夹
    ├── .env               <-- 密钥配置文件
    ├── __init__.py        <-- 空文件
    └── agent.py           <-- 主应用代码
```

**在 `local_travel_agent` 文件夹内创建/编辑 `.env` 文件：**
```text
OLLAMA_API_BASE=http://localhost:11434
GOOGLE_API_KEY=your_google_cloud_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

#### 步骤 4：构建旅游代理（`agent.py`）

此代理使用 Google ADK 的 **Fan-Out / Gather** 模式：

1. **Fan-Out** — `ParallelAgent` 并行运行五个专业子代理。每个子代理通过 `output_key` 将其输出保存到 session 状态。
2. **Gather** — 合成 `LlmAgent` 读取所有状态键并生成最终行程。
3. **编排** — `SequentialAgent` 串联两个步骤：并行研究 → 合成。

> **⚠️ 本地模型重要注意事项：** 与云端模型（Gemini、GPT）不同，像 Gemma 这样的本地模型会"幻觉"工具名称 — 它们会编造像 `function_response` 这样的虚假函数名，而不是调用真实工具。**请务必在代理指令中明确标注正确的工具函数名称**（例如：`"tavily-search"`、`"maps_search_places"`）。

在 `local_travel_agent` 文件夹内创建 `agent.py`（代码请参考英文版）。

**与网上常见错误模式的主要差异：**

| 错误 ❌ | 正确 ✅ | 原因 |
|---|---|---|
| `from google.adk.tools import McpTool` | `from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioServerParameters` | 使用正确类名的完整路径导入 |
| `McpTool(command=..., args=...)` | `MCPToolset(connection_params=StdioServerParameters(command=..., args=...))` | MCP 工具需要 `StdioServerParameters` 包装器 |
| `@google/mcp-search-server` | `tavily-mcp@latest` | Google Custom Search 即使免费方案也需付费设置；Tavily 每月 1,000 次免费且无需付费 |
| `@google/mcp-maps-server` | `@modelcontextprotocol/server-google-maps` | 使用官方 MCP 服务器 |
| `ParallelAgent(agents=[...])` | `ParallelAgent(sub_agents=[...])` | 参数名称是 `sub_agents` |
| `ParallelAgent(instruction="...")` | 移除 `instruction` | `ParallelAgent` 不接受 `instruction` |
| 工具幻觉导致应用崩溃 | 使用 `on_tool_error_callback` | 本地 LLM 必然会编造工具名称。回调可拦截 `ValueError` 并让模型自我修正 |

#### 步骤 5：测试应用

由于虚拟环境和 ADK 安装位于父 `ADK` 文件夹中，**您必须从该父文件夹启动 Web 服务器。**

```bash
# 1. 确保您在 ADK 父文件夹中（不是在 local_travel_agent 里面）
cd path/to/your/ADK

# 2. 激活虚拟环境
source adk_env/bin/activate

# 3. 启动 Web 服务器
adk web
```

打开浏览器并导航至终端显示的本地 URL（通常是 `http://localhost:8000`）。从下拉菜单中选择 `local_travel_agent`，输入类似"规划东京3天旅行"的提示词，然后执行！

#### 故障排除

| 症状 | 原因 | 解决方案 |
|---|---|---|
| `MCP Tool requires Python 3.10 or above` | 虚拟环境使用 Python 3.9 | 使用 `uv venv adk_env --python 3.12` 重新创建 |
| `cannot import name 'McpToolset'` | 类名错误 | 使用 `MCPToolset`（MCP 大写） |
| `Model ollama/... not found` | `litellm` 未安装 | 运行 `uv pip install litellm` |
| `npm error 404 Not Found` | 虚假的包名 | 搜索使用 `tavily-mcp@latest`，地图使用 `@modelcontextprotocol/server-google-maps` |
| `Tool 'function_response' not found` | 本地模型幻觉工具名称 | 在指令中明确标注正确的工具名称 |
| `ParallelAgent() got unexpected keyword 'instruction'` | ParallelAgent 不接受 instruction | 移除 `instruction=` |
| `ParallelAgent() got unexpected keyword 'agents'` | 参数名称错误 | 使用 `sub_agents=` 而非 `agents=` |

[⬆️ 回到顶部](#-gemma4-adk--local-travel-agent)