import asyncio
from typing import Any, Dict
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from app.config import settings
from app.mcp_client import SpotifyMCPClient
from app.tool_registry import ToolRegistry
from app.agent_service import SpotifyAgent
from app.playback import PlaybackWatcher

# Service singletons
mcp_client = SpotifyMCPClient(settings.python_path, settings.server_dir)
tool_registry = ToolRegistry(mcp_client)
agent = SpotifyAgent(tool_registry=tool_registry, config=settings)
playback_watcher = PlaybackWatcher(mcp_client=mcp_client)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Validate required Hugging Face token on startup
    settings.validate_llm_token()

    # Establish persistent connection to Spotify MCP server
    await mcp_client.start()

    # Warm up cached LangChain tools
    try:
        await tool_registry.warm_up()
    except Exception as e:
        print(f"Warning: Failed to warm up tools cache: {e}")

    yield

    # Disconnect MCP client on shutdown
    await mcp_client.stop()


app = FastAPI(title="Spotify AI Assistant Gateway", lifespan=lifespan)


class TestRequest(BaseModel):
    message: str


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/test_agent")
async def test_agent(request: TestRequest) -> Dict[str, Any]:
    """Test endpoint to run LangChain tool-calling iteration with Spotify MCP server."""
    try:
        final_text, message_count = await agent.ainvoke(request.message)
        return {
            "user_message": request.message,
            "ai_response": final_text,
            "messages_count": message_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")


@app.websocket("/chat")
async def chat_endpoint(websocket: WebSocket) -> None:
    """WebSocket endpoint to receive client requests and stream responses."""
    await websocket.accept()

    conversation_history = agent.create_initial_history()

    async def on_playback_change(playback_data: Dict[str, Any]) -> None:
        await websocket.send_json({
            "type": "playback",
            "content": playback_data,
        })

    polling_task = asyncio.create_task(playback_watcher.watch(on_playback_change))

    try:
        while True:
            data = await websocket.receive_json()
            user_message = data.get("message", "")
            if not user_message:
                continue

            conversation_history.append(HumanMessage(content=user_message))

            async def send_token(token: str) -> None:
                await websocket.send_json({
                    "type": "text",
                    "content": token,
                })

            async def send_status(status_msg: str) -> None:
                await websocket.send_json({
                    "type": "status",
                    "content": status_msg,
                })

            await agent.astream_turn(
                conversation_history=conversation_history,
                on_token=send_token,
                on_status=send_status,
            )

            await websocket.send_json({"type": "done"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({
                "type": "error",
                "content": f"WebSocket error: {str(e)}",
            })
        except Exception:
            pass
    finally:
        polling_task.cancel()
