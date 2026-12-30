import ast
import asyncio
import json
from typing import Any, Awaitable, Callable, Dict, Optional
from app.mcp_client import SpotifyMCPClient


class PlaybackWatcher:
    """Monitors Spotify playback state changes in the background and fires callbacks."""

    def __init__(self, mcp_client: SpotifyMCPClient, poll_interval: float = 2.0) -> None:
        self._mcp_client = mcp_client
        self._poll_interval = poll_interval

    async def watch(
        self,
        on_change: Callable[[Dict[str, Any]], Awaitable[None]],
        access_token: Optional[str] = None,
        token_provider: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        """Polls Spotify playback and notifies callback when playback data changes."""
        last_playback: Optional[Dict[str, Any]] = None
        try:
            while True:
                try:
                    current_token = token_provider() if token_provider is not None else access_token
                    arguments: Dict[str, Any] = {}
                    if current_token:
                        arguments["access_token"] = current_token

                    result = await self._mcp_client.call_tool("get_current_playback", arguments=arguments)
                    contents = getattr(result, "content", [])
                    if contents and len(contents) > 0:
                        text_content = getattr(contents[0], "text", "")
                        try:
                            playback_data = json.loads(text_content)
                        except json.JSONDecodeError:
                            playback_data = ast.literal_eval(text_content)

                        if playback_data != last_playback:
                            last_playback = playback_data
                            await on_change(playback_data)
                except Exception as e:
                    print(f"Playback polling error: {e}")

                await asyncio.sleep(self._poll_interval)
        except asyncio.CancelledError:
            pass
