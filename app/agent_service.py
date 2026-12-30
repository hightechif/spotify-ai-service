import asyncio
import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from pydantic import SecretStr
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from app.config import Settings, settings
from app.thought_filter import ThoughtFilter, strip_thoughts
from app.tool_registry import ToolRegistry
from app.intent_detector import FastPathDetector, FastPathIntent
from app.security import sanitize_tool_args

logger = logging.getLogger("spotify-ai-service.agent")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful Spotify AI Assistant. "
    "You have tools to pause, play, skip, adjust volume, and search for tracks/playlists on Spotify. "
    "Use tools whenever the user requests actions on Spotify. "
    "If you call a tool, wait for the result, then summarize it to the user. "
    "Always reply in a concise and friendly manner."
)


def _tool_error_text(tool_output: str) -> str:
    """Returns the message inside an MCP tool's {"error": message} result, or the raw output."""
    try:
        return str(json.loads(tool_output)["error"])
    except (ValueError, KeyError, TypeError):
        return tool_output


class SpotifyAgent:
    """Orchestrates LLM interaction, tool bindings, and multi-turn iterative execution."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        config: Settings = settings,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tool_iterations: int = 3,
        max_concurrency: int = 5,
    ) -> None:
        self._tool_registry = tool_registry
        self._config = config
        self._system_prompt = system_prompt
        self._max_tool_iterations = max_tool_iterations
        self._tool_semaphore = asyncio.Semaphore(max_concurrency)

    def get_llm(self) -> ChatOpenAI:
        """Initializes and returns the ChatOpenAI client using Hugging Face Router."""
        self._config.validate_llm_token()
        return ChatOpenAI(
            base_url=self._config.hf_base_url,
            api_key=SecretStr(self._config.hf_token),
            model=self._config.hf_model,
            temperature=0,
        )

    def create_initial_history(self) -> List[Any]:
        """Creates conversation history initialized with the Spotify assistant system prompt."""
        return [SystemMessage(content=self._system_prompt)]

    async def _execute_tool_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        tool_map: Dict[str, StructuredTool],
        on_tool_start: Optional[Callable[[str], Awaitable[None]]] = None,
        on_tool_error: Optional[Callable[[str, str], Awaitable[None]]] = None,
        access_token: Optional[str] = None,
    ) -> List[ToolMessage]:
        """Executes tool calls in parallel with bounded concurrency and returns synthesized ToolMessage responses."""
        async def execute_single(tc: Dict[str, Any]) -> ToolMessage:
            async with self._tool_semaphore:
                tool_name = tc.get("name", "")
                tool_args = dict(tc.get("args", {}))
                tool_id = tc.get("id", "")

                # The session decides the account. Overwrite any value the model supplied.
                tool_args["access_token"] = access_token

                if on_tool_start:
                    await on_tool_start(tool_name)

                logger.debug(
                    "Executing tool '%s' with arguments: %s",
                    tool_name,
                    sanitize_tool_args(tool_args),
                )

                if tool_name in tool_map:
                    tool = tool_map[tool_name]
                    if tool.coroutine is not None:
                        try:
                            tool_result = await tool.coroutine(**tool_args)
                        except Exception as err:
                            tool_result = f"Error executing tool: {err}"
                    else:
                        tool_result = "Error: Tool is synchronous and lacks an async coroutine."
                else:
                    tool_result = f"Error: Tool '{tool_name}' not found."

                res_str = str(tool_result).lower()
                if "missing/invalid/expired" in res_str or "401" in res_str or "token expired" in res_str:
                    if on_tool_error:
                        await on_tool_error("Spotify session expired. Refreshing token...", "TOKEN_EXPIRED")

                return ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id,
                )

        return list(await asyncio.gather(*(execute_single(tc) for tc in tool_calls)))

    async def ainvoke(
        self, user_message: str, access_token: Optional[str] = None
    ) -> Tuple[str, int]:
        """Executes a complete multi-turn tool calling iteration and returns (final_text, message_count)."""
        intent = FastPathDetector.detect(user_message)
        if intent is not None:
            tool_args: Dict[str, Any] = dict(intent.tool_args)
            if access_token and "access_token" not in tool_args:
                tool_args["access_token"] = access_token
            try:
                res = await self._tool_registry.mcp_client.call_tool(intent.tool_name, tool_args)
                final_msg = intent.confirmation_message
                if hasattr(res, "content") and res.content:
                    text_content = res.content[0].text if hasattr(res.content[0], "text") else str(res.content[0])
                    if "error" in text_content.lower():
                        if "missing/invalid/expired" in text_content.lower() or "401" in text_content or "token expired" in text_content.lower():
                            final_msg = "Spotify session expired. Refreshing token..."
                        elif "no_active_device" in text_content.lower() or "no active device" in text_content.lower():
                            final_msg = "No active Spotify device found. Please open Spotify on a device."
                        else:
                            final_msg = f"Failed to execute {intent.action_type}: {_tool_error_text(text_content)}"
            except Exception as err:
                final_msg = f"Failed to execute {intent.action_type}: {err}"
            return final_msg, 2

        llm = self.get_llm()
        tools = await self._tool_registry.get_tools()
        tool_map = {tool.name: tool for tool in tools}
        llm_with_tools = llm.bind_tools(tools)

        messages: List[Any] = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=user_message),
        ]

        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        for _ in range(self._max_tool_iterations):
            tool_calls = getattr(response, "tool_calls", [])
            if not tool_calls:
                break

            tool_messages = await self._execute_tool_calls(
                tool_calls, tool_map, access_token=access_token
            )
            messages.extend(tool_messages)

            response = await llm_with_tools.ainvoke(messages)
            messages.append(response)

        raw_text = getattr(response, "content", "")
        final_text = strip_thoughts(raw_text if isinstance(raw_text, str) else str(raw_text))
        return final_text, len(messages)

    async def astream_turn(
        self,
        conversation_history: List[Any],
        on_token: Callable[[str], Awaitable[None]],
        on_status: Callable[[str], Awaitable[None]],
        access_token: Optional[str] = None,
        on_error: Optional[Callable[[str, Optional[str]], Awaitable[None]]] = None,
    ) -> None:
        """Executes a streaming turn over conversation history, handling reasoning filters and tool iterations."""
        llm = self.get_llm()
        tools = await self._tool_registry.get_tools()
        tool_map = {tool.name: tool for tool in tools}
        llm_with_tools = llm.bind_tools(tools)

        for _ in range(self._max_tool_iterations):
            await on_status("Thinking...")

            thought_filter = ThoughtFilter()
            full_response = None

            async for chunk in llm_with_tools.astream(conversation_history):
                if full_response is None:
                    full_response = chunk
                else:
                    full_response = full_response + chunk  # type: ignore

                if chunk.content and isinstance(chunk.content, str):
                    clean_text = thought_filter.filter_chunk(chunk.content)
                    if clean_text:
                        await on_token(clean_text)

            trailing_text = thought_filter.flush()
            if trailing_text:
                await on_token(trailing_text)

            if full_response is None:
                break

            conversation_history.append(full_response)

            tool_calls = getattr(full_response, "tool_calls", [])
            if not tool_calls:
                break

            async def notify_tool_start(tool_name: str) -> None:
                await on_status(f"Calling tool {tool_name}...")

            async def notify_tool_error(err_msg: str, err_code: str) -> None:
                if on_error:
                    await on_error(err_msg, err_code)

            tool_messages = await self._execute_tool_calls(
                tool_calls,
                tool_map,
                on_tool_start=notify_tool_start,
                on_tool_error=notify_tool_error,
                access_token=access_token,
            )
            conversation_history.extend(tool_messages)

    async def try_fast_path(
        self,
        user_message: str,
        conversation_history: List[Any],
        on_token: Callable[[str], Awaitable[None]],
        on_status: Callable[[str], Awaitable[None]],
        access_token: Optional[str] = None,
        on_error: Optional[Callable[[str, Optional[str]], Awaitable[None]]] = None,
    ) -> bool:
        """Attempts to execute user_message via FastPathDetector.

        If matched, directly calls the Spotify MCP tool over SSE, streams status & confirmation,
        appends synthetic HumanMessage and AIMessage to conversation_history, and returns True.
        If not matched, returns False so caller can fall back to astream_turn().
        """
        intent = FastPathDetector.detect(user_message)
        if intent is None:
            return False

        await on_status(f"Executing {intent.action_type}...")

        tool_args: Dict[str, Any] = dict(intent.tool_args)
        if access_token and "access_token" not in tool_args:
            tool_args["access_token"] = access_token

        is_token_expired = False
        try:
            res = await self._tool_registry.mcp_client.call_tool(intent.tool_name, tool_args)
            final_msg = intent.confirmation_message

            # Check for structured error responses from Spotify API
            if hasattr(res, "content") and res.content:
                text_content = res.content[0].text if hasattr(res.content[0], "text") else str(res.content[0])
                if "error" in text_content.lower():
                    if "missing/invalid/expired" in text_content.lower() or "401" in text_content or "token expired" in text_content.lower():
                        final_msg = "Spotify session expired. Refreshing token..."
                        is_token_expired = True
                    elif "no_active_device" in text_content.lower() or "no active device" in text_content.lower():
                        final_msg = "No active Spotify device found. Please open Spotify on a device."
                    else:
                        final_msg = f"Failed to execute {intent.action_type}: {_tool_error_text(text_content)}"
        except Exception as err:
            err_str = str(err).lower()
            if "missing/invalid/expired" in err_str or "401" in err_str or "token expired" in err_str:
                final_msg = "Spotify session expired. Refreshing token..."
                is_token_expired = True
            else:
                final_msg = f"Failed to execute {intent.action_type}: {err}"

        if is_token_expired and on_error:
            await on_error(final_msg, "TOKEN_EXPIRED")

        # Stream confirmation token
        await on_token(final_msg)

        # Synchronize conversation history with synthetic turns
        conversation_history.append(HumanMessage(content=user_message))
        conversation_history.append(AIMessage(content=final_msg))

        return True
