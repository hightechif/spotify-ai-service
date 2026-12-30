import os
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional
from contextlib import asynccontextmanager
import asyncio
from mcp import ClientSession
from mcp.client.sse import sse_client
from app.security import sanitize_tool_args

logger = logging.getLogger(__name__)


class SpotifyMCPClient:
    def __init__(
        self,
        mcp_url: Optional[str] = None,
        python_path: Optional[str] = None,
        server_script_dir: Optional[str] = None,
        max_retries: int = 5,
        retry_delay: float = 2.0,
    ) -> None:
        if mcp_url and (mcp_url.startswith("http://") or mcp_url.startswith("https://")):
            self.mcp_url = mcp_url
        else:
            self.mcp_url = os.getenv("SPOTIFY_MCP_URL", "http://127.0.0.1:8001/sse")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.session: Optional[ClientSession] = None
        self._client_context: Optional[Any] = None
        self._session_context: Optional[Any] = None
        self._lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        """Indicates whether the SSE ClientSession is actively connected."""
        return self.session is not None

    async def start(self) -> ClientSession:
        """Start the MCP connection and initialize the session with retry resilience."""
        async with self._lock:
            if self.session is not None:
                return self.session

            # Clean up any partial state
            await self._cleanup()

            last_error: Optional[Exception] = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    logger.info(
                        f"Connecting to Spotify MCP Server at {self.mcp_url} (attempt {attempt}/{self.max_retries})..."
                    )
                    self._client_context = sse_client(self.mcp_url)
                    read_stream, write_stream = await self._client_context.__aenter__()
                    self._session_context = ClientSession(read_stream, write_stream)
                    session = await self._session_context.__aenter__()
                    await session.initialize()
                    self.session = session
                    logger.info("Successfully connected to Spotify MCP Server over SSE.")
                    return session
                except Exception as e:
                    last_error = e
                    logger.warning(
                        f"Attempt {attempt}/{self.max_retries} failed to connect to {self.mcp_url}: {e}"
                    )
                    await self._cleanup()
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_delay)

            raise RuntimeError(
                f"Failed to connect to Spotify MCP server at {self.mcp_url} after {self.max_retries} attempts: {last_error}"
            ) from last_error

    async def stop(self) -> None:
        """Stop the MCP connection and cleanup."""
        async with self._lock:
            await self._cleanup()

    async def _cleanup(self) -> None:
        if self._session_context is not None:
            try:
                await self._session_context.__aexit__(None, None, None)
            except Exception:
                pass
            self._session_context = None

        if self._client_context is not None:
            try:
                await self._client_context.__aexit__(None, None, None)
            except Exception:
                pass
            self._client_context = None

        self.session = None

    @asynccontextmanager
    async def connect(self) -> AsyncGenerator[ClientSession, None]:
        """Async context manager to manage connection to the Spotify MCP stdio server."""
        session = await self.start()
        try:
            yield session
        finally:
            await self.stop()

    async def ensure_connected(self) -> ClientSession:
        """Ensure the session is connected, reconnecting if necessary."""
        if self.session is None:
            return await self.start()
        return self.session

    async def list_tools(self) -> List[Any]:
        """List all tools available on the Spotify MCP server with auto-reconnect."""
        try:
            session = await self.ensure_connected()
            response = await session.list_tools()
            return getattr(response, "tools", [])
        except Exception:
            # Clear session to force reconnect on next call
            await self.stop()
            # Try once more
            session = await self.ensure_connected()
            response = await session.list_tools()
            return getattr(response, "tools", [])

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Call a specific tool on the Spotify MCP server with auto-reconnect."""
        logger.debug("Calling MCP tool '%s' with sanitized arguments: %s", name, sanitize_tool_args(arguments))
        try:
            session = await self.ensure_connected()
            return await session.call_tool(name, arguments)
        except Exception:
            # Clear session to force reconnect on next call
            await self.stop()
            # Try once more
            session = await self.ensure_connected()
            return await session.call_tool(name, arguments)
