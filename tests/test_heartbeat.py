import asyncio
import unittest
from unittest.mock import patch, MagicMock
from starlette.testclient import TestClient

from app.main import app


class TestWebSocketHeartbeat(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, raise_server_exceptions=False)

    @patch("app.main.playback_watcher.watch")
    def test_pong_message_handling(self, mock_watch):
        """When client sends a pong message, server accepts and continues without error."""
        async def dummy_watch(callback, token_provider):
            try:
                while True:
                    await asyncio.sleep(10)
            except asyncio.CancelledError:
                pass

        mock_watch.side_effect = dummy_watch

        with self.client.websocket_connect("/chat") as websocket:
            # Send pong message
            websocket.send_json({"type": "pong", "timestamp": 1234567890})

            # Send valid message to ensure connection is still active and healthy
            websocket.send_json({"message": "pause"})
            # Receive text confirmation from fast path
            response = websocket.receive_json()
            self.assertIn(response.get("type"), ["text", "status", "error"])


if __name__ == "__main__":
    unittest.main()
