import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage

from app.agent_service import SpotifyAgent
from app.config import Settings


class TestTokenExpiryProtocol(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mock_registry = MagicMock()
        self.mock_client = MagicMock()
        self.mock_registry.mcp_client = self.mock_client
        self.config = Settings(
            mcp_url="http://127.0.0.1:8001/sse",
            hf_token="test_token",
            hf_base_url="https://router.huggingface.co/v1",
            hf_model="Qwen/Qwen3.8-27B:ovhcloud",
        )
        self.agent = SpotifyAgent(tool_registry=self.mock_registry, config=self.config)

    async def test_fast_path_emits_token_expired_on_401(self):
        """When an MCP call fails with 401/expired token, try_fast_path invokes on_error with TOKEN_EXPIRED."""
        # Mock MCP tool response containing 401 error
        mock_tool_result = MagicMock()
        mock_content = MagicMock()
        mock_content.text = "Error calling Spotify API: 401 Unauthorized, missing/invalid/expired access token"
        mock_tool_result.content = [mock_content]
        self.mock_client.call_tool = AsyncMock(return_value=mock_tool_result)

        history = []
        tokens = []
        statuses = []
        errors = []

        async def on_token(t):
            tokens.append(t)

        async def on_status(s):
            statuses.append(s)

        async def on_error(err_msg, err_code=None):
            errors.append((err_msg, err_code))

        handled = await self.agent.try_fast_path(
            user_message="pause",
            conversation_history=history,
            on_token=on_token,
            on_status=on_status,
            access_token="expired_token_123",
            on_error=on_error,
        )

        self.assertTrue(handled)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0][1], "TOKEN_EXPIRED")
        self.assertIn("Spotify session expired", errors[0][0])
        self.assertIn("Spotify session expired", tokens[0])

    async def test_fast_path_does_not_claim_success_when_the_tool_fails(self):
        """A tool error the gateway has no special handling for is shown to the user."""
        content = MagicMock(text='{"error": "Spotify account not connected."}')
        self.mock_client.call_tool = AsyncMock(return_value=MagicMock(content=[content]))
        tokens = []

        async def on_token(t):
            tokens.append(t)

        await self.agent.try_fast_path("pause", [], on_token=on_token, on_status=AsyncMock())
        http_text, _ = await self.agent.ainvoke("pause")

        for text in ("".join(tokens), http_text):
            self.assertIn("Spotify account not connected.", text)
            self.assertNotIn("Playback paused", text)

    async def test_session_token_wins_over_a_token_supplied_by_the_model(self):
        """The model cannot choose which account a tool call runs on."""
        for session_token in ("user_token", None):
            for model_token in (None, "made_up"):
                with self.subTest(session=session_token, model=model_token):
                    received = []

                    async def pause(**kwargs):
                        received.append(kwargs.get("access_token"))
                        return "ok"

                    tool = MagicMock(coroutine=pause)
                    tool.name = "pause_playback"
                    self.mock_registry.get_tools = AsyncMock(return_value=[tool])
                    call = {"name": "pause_playback", "args": {"access_token": model_token}, "id": "1"}
                    llm = MagicMock()
                    llm.bind_tools.return_value.ainvoke = AsyncMock(
                        side_effect=[AIMessage(content="", tool_calls=[call]), AIMessage(content="done")]
                    )
                    with patch.object(self.agent, "get_llm", return_value=llm):
                        await self.agent.ainvoke("please stop the song", access_token=session_token)

                    self.assertEqual(received, [session_token])


if __name__ == "__main__":
    unittest.main()
