import asyncio
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from pydantic import SecretStr
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from app.config import Settings, settings
from app.thought_filter import ThoughtFilter, strip_thoughts
from app.tool_registry import ToolRegistry

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful Spotify AI Assistant. "
    "You have tools to pause, play, skip, adjust volume, and search for tracks/playlists on Spotify. "
    "Use tools whenever the user requests actions on Spotify. "
    "If you call a tool, wait for the result, then summarize it to the user. "
    "Always reply in a concise and friendly manner."
)


class SpotifyAgent:
    """Orchestrates LLM interaction, tool bindings, and multi-turn iterative execution."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        config: Settings = settings,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tool_iterations: int = 3,
    ) -> None:
        self._tool_registry = tool_registry
        self._config = config
        self._system_prompt = system_prompt
        self._max_tool_iterations = max_tool_iterations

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
    ) -> List[ToolMessage]:
        """Executes tool calls in parallel and returns synthesized ToolMessage responses."""
        async def execute_single(tc: Dict[str, Any]) -> ToolMessage:
            tool_name = tc.get("name", "")
            tool_args = tc.get("args", {})
            tool_id = tc.get("id", "")

            if on_tool_start:
                await on_tool_start(tool_name)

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

            return ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_id,
            )

        return list(await asyncio.gather(*(execute_single(tc) for tc in tool_calls)))

    async def ainvoke(self, user_message: str) -> Tuple[str, int]:
        """Executes a complete multi-turn tool calling iteration and returns (final_text, message_count)."""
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

            tool_messages = await self._execute_tool_calls(tool_calls, tool_map)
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

            tool_messages = await self._execute_tool_calls(
                tool_calls,
                tool_map,
                on_tool_start=notify_tool_start,
            )
            conversation_history.extend(tool_messages)
