import asyncio
import time
from typing import Any, Dict, Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from app.config import settings
from app.mcp_client import SpotifyMCPClient
from app.tool_registry import ToolRegistry
from app.agent_service import SpotifyAgent
from app.playback import PlaybackWatcher
from app.security import ConnectionRateLimiter

# Service singletons
mcp_client = SpotifyMCPClient(mcp_url=settings.mcp_url)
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


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Response:
    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


class TestRequest(BaseModel):
    message: str
    access_token: Optional[str] = None


@app.get("/health")
async def health_check() -> JSONResponse:
    checks: Dict[str, str] = {}
    is_healthy = True

    # 1. LLM Credential check
    has_llm_token = bool(settings.hf_token and settings.hf_token != "your_huggingface_token_here")
    checks["llm_token"] = "ok" if has_llm_token else "missing_or_invalid"
    if not has_llm_token:
        is_healthy = False

    # 2. MCP SSE Transport check
    mcp_status = "connected" if mcp_client.is_connected else "disconnected"
    checks["mcp_sse_transport"] = mcp_status
    if not mcp_client.is_connected:
        is_healthy = False

    # 3. Secret provider check
    checks["secrets_provider"] = "gcp_secret_manager" if settings.gcp_project_id else "environment"

    status_str = "healthy" if is_healthy else "degraded"
    status_code = 200 if is_healthy else 503

    return JSONResponse(
        status_code=status_code,
        content={
            "status": status_str,
            "checks": checks,
        },
    )


@app.post("/test_agent")
async def test_agent(request: TestRequest) -> Dict[str, Any]:
    """Test endpoint to run LangChain tool-calling iteration with Spotify MCP server."""
    try:
        final_text, message_count = await agent.ainvoke(
            request.message, access_token=request.access_token
        )
        return {
            "user_message": request.message,
            "ai_response": final_text,
            "messages_count": message_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")


@app.websocket("/chat")
async def chat_endpoint(websocket: WebSocket, token: Optional[str] = None) -> None:
    """WebSocket endpoint to receive client requests and stream responses."""
    await websocket.accept()

    current_token: Optional[str] = token or websocket.query_params.get("token")

    def get_current_token() -> Optional[str]:
        return current_token

    conversation_history = agent.create_initial_history()
    rate_limiter = ConnectionRateLimiter(max_requests=30, window_seconds=60.0)

    async def on_playback_change(playback_data: Dict[str, Any]) -> None:
        await websocket.send_json({
            "type": "playback",
            "content": playback_data,
        })

    polling_task = asyncio.create_task(
        playback_watcher.watch(on_playback_change, token_provider=get_current_token)
    )

    async def heartbeat_loop() -> None:
        try:
            while True:
                await asyncio.sleep(30)
                await websocket.send_json({
                    "type": "ping",
                    "timestamp": int(time.time() * 1000),
                })
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    heartbeat_task = asyncio.create_task(heartbeat_loop())

    try:
        while True:
            data = await websocket.receive_json()

            # Handle heartbeat pong packet
            if data.get("type") == "pong":
                continue

            # Handle dynamic auth packet
            if data.get("type") == "auth":
                new_token = data.get("token")
                if new_token:
                    current_token = new_token
                    await websocket.send_json({"type": "auth_ok", "status": "Token updated"})
                continue

            if data.get("token"):
                current_token = data.get("token")

            user_message = data.get("message", "")
            if not user_message:
                continue

            if len(user_message) > 2000:
                await websocket.send_json({
                    "type": "error",
                    "content": "Message exceeds maximum allowed length (2000 characters).",
                })
                await websocket.send_json({"type": "done"})
                continue

            if not rate_limiter.check_and_record():
                await websocket.send_json({
                    "type": "error",
                    "content": "Rate limit exceeded. Please wait a moment.",
                })
                await websocket.send_json({"type": "done"})
                continue

            async def send_token(token_str: str) -> None:
                await websocket.send_json({
                    "type": "text",
                    "content": token_str,
                })

            async def send_status(status_msg: str) -> None:
                await websocket.send_json({
                    "type": "status",
                    "content": status_msg,
                })

            async def send_error(err_msg: str, err_code: Optional[str] = None) -> None:
                payload: Dict[str, Any] = {
                    "type": "error",
                    "content": err_msg,
                }
                if err_code:
                    payload["error_code"] = err_code
                await websocket.send_json(payload)

            # Check fast-path playback execution before invoking Cloud LLM
            fast_path_handled = await agent.try_fast_path(
                user_message=user_message,
                conversation_history=conversation_history,
                on_token=send_token,
                on_status=send_status,
                access_token=current_token,
                on_error=send_error,
            )

            if not fast_path_handled:
                conversation_history.append(HumanMessage(content=user_message))
                await agent.astream_turn(
                    conversation_history=conversation_history,
                    on_token=send_token,
                    on_status=send_status,
                    access_token=current_token,
                    on_error=send_error,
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
        heartbeat_task.cancel()
