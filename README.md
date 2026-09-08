# Spotify AI Assistant Gateway (`spotify-ai-service`)

This directory houses the backend gateway service for the Spotify AI Assistant. It is implemented in Python 3.12+ using **FastAPI**, **LangChain** (`langchain-openai`), and the **MCP Python SDK**.

The gateway acts as the orchestrator: it establishes a connection to the local `spotify-mcp-server` over a stdio subprocess, routes user requests from the Android app to remote Cloud AI inference via the **Hugging Face Router** (`Qwen/Qwen3.8-27B:ovhcloud`), filters out internal reasoning/thinking tokens, and manages real-time status and playback streaming over WebSockets.

---

## 🚀 Key Features

- **Cloud LLM Tool Calling**: Leverages high-parameter remote reasoning (`Qwen/Qwen3.8-27B:ovhcloud`) via Hugging Face Router for zero local GPU/CPU overhead and reliable Spotify tool calling.
- **Thought Token Filtering**: Integrates `ThoughtFilter` to suppress internal reasoning deltas and `<think>...</think>` tags during streaming, ensuring the mobile client receives only user-facing text.
- **Modular Package Structure**: Organized into an `app/` package (`config`, `agent_service`, `tool_registry`, `playback`, `thought_filter`, `mcp_client`, `main`).
- **WebSocket Agent Streaming**: A reactive `/chat` endpoint that streams token-by-token LLM textual responses and tool calling lifecycle states (e.g. `Thinking...`, `Calling tool search_spotify...`).
- **Dynamic Path Resolution**: Automatically locates the adjacent `spotify-mcp-server` and virtual environment without hardcoding absolute paths. Can be overridden in `.env` if needed.
- **Asynchronous Playback Sync**: Runs a background async watcher (`PlaybackWatcher`) that polls the Spotify API every 2 seconds and broadcasts playback events (track, artist, album art, play status, volume, device) down to the client.
- **Strict Type Safety**: Fully type-annotated code validated by `mypy`.

---

## 📁 Directory Structure

```
spotify-ai-service/
├── app/
│   ├── __init__.py          # Package initializer
│   ├── main.py              # FastAPI app definition & WebSocket route handlers
│   ├── config.py            # Centralized settings & dynamic repo root resolution
│   ├── agent_service.py     # SpotifyAgent orchestration & execution loops
│   ├── tool_registry.py     # MCP-to-LangChain adapter & thread-safe caching
│   ├── playback.py          # Spotify playback watcher
│   ├── thought_filter.py    # Thought & reasoning token filter
│   └── mcp_client.py        # Stdio MCP client
├── tests/
│   ├── __init__.py
│   └── test_qwen_remote.py  # Standalone remote inference test
├── main.py                  # Root convenience re-export (`from app.main import app`)
├── pyproject.toml
├── README.md
├── .env
└── .env.example
```

---

## 🛠️ Prerequisites

1. **Python 3.12+**
2. **uv** (Python package manager):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. **Hugging Face Account & Token**:
   Generate a User Access Token with inference permissions from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

---

## ⚙️ Environment Configuration

Copy the example configuration file and fill in your developer credentials:

```bash
cp .env.example .env
```

### Configuration Parameters

| Key                       | Description                                                    | Default / Example                  |
| :------------------------ | :------------------------------------------------------------- | :--------------------------------- |
| `SPOTIFY_CLIENT_ID`       | Your Spotify developer client ID                               | `your_spotify_client_id_here`      |
| `SPOTIFY_CLIENT_SECRET`   | Your Spotify developer client secret                           | `your_spotify_client_secret_here`  |
| `SPOTIFY_REFRESH_TOKEN`   | Generated Spotify refresh token                                | `your_spotify_refresh_token_here`  |
| `HF_TOKEN`                | Hugging Face User Access Token for remote inference            | `hf_...`                           |
| `HF_BASE_URL`             | Hugging Face OpenAI-compatible router URL                      | `https://router.huggingface.co/v1` |
| `HF_MODEL`                | Qwen model ID on Hugging Face router                           | `Qwen/Qwen3.8-27B:ovhcloud`        |
| `SPOTIFY_MCP_SERVER_DIR`  | (Optional) Path override for the MCP server folder             | _Adjacent directory_               |
| `SPOTIFY_MCP_PYTHON_PATH` | (Optional) Path override for the virtualenv python interpreter | _Adjacent directory virtualenv_    |
| `SPOTIFY_REDIRECT_PORT`   | Port to use for Spotify callback authorization                 | `8888`                             |

---

## 🏃 Running the Server

### 1. Install Dependencies

Sync project dependencies using `uv`:

```bash
uv sync
```

### 2. Start the Service

Start the FastAPI server using `uvicorn`. Make sure to bind to `0.0.0.0` so that external devices (like your physical Android phone on the same WiFi network) can access the service:

```bash
# Preferred package path:
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

# Or via backward-compatible root entrypoint:
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## 🧪 Testing & Verification

### Static Type Checks

Run type diagnostics using `mypy`:

```bash
uv run mypy .
```

### Standalone Inference Verification

Test remote Qwen connectivity on the Hugging Face Router:

```bash
uv run python tests/test_qwen_remote.py
```
