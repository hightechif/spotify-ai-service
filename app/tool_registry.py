import asyncio
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, create_model
from langchain_core.tools import StructuredTool
from app.mcp_client import SpotifyMCPClient


def make_pydantic_model(schema: Dict[str, Any]) -> type[BaseModel]:
    """Dynamically generates a Pydantic model from a JSON Schema representation."""
    properties = schema.get("properties", {})
    required = schema.get("required", [])

    fields: Dict[str, Any] = {}
    for name, prop in properties.items():
        t: Any = str
        prop_type = prop.get("type")
        if prop_type == "integer":
            t = int
        elif prop_type == "boolean":
            t = bool
        elif prop_type == "number":
            t = float
        elif prop_type == "array":
            t = list

        if name not in required:
            t = Optional[t]

        default = prop.get("default", ... if name in required else None)
        fields[name] = (t, default)

    return create_model("DynamicToolModel", **fields)


class ToolRegistry:
    """Manages discovery, schema translation, and caching of Spotify MCP tools."""

    def __init__(self, mcp_client: SpotifyMCPClient) -> None:
        self._mcp_client = mcp_client
        self._cached_tools: Optional[List[StructuredTool]] = None
        self._lock = asyncio.Lock()

    @property
    def mcp_client(self) -> SpotifyMCPClient:
        return self._mcp_client

    async def get_tools(self) -> List[StructuredTool]:
        """Exposes Spotify MCP Tools as LangChain StructuredTool instances, with caching."""
        async with self._lock:
            if self._cached_tools is not None:
                return self._cached_tools

            mcp_tools = await self._mcp_client.list_tools()
            lc_tools: List[StructuredTool] = []

            for tool in mcp_tools:
                name = getattr(tool, "name", "")
                description = getattr(tool, "description", "")
                input_schema = getattr(tool, "inputSchema", {})

                def create_tool_func(tool_name: str) -> Callable[..., Any]:
                    async def tool_func(**kwargs: Any) -> str:
                        response = await self._mcp_client.call_tool(tool_name, kwargs)
                        contents = getattr(response, "content", [])
                        texts = [
                            getattr(c, "text", "")
                            for c in contents
                            if getattr(c, "type", "") == "text"
                        ]
                        return "\n".join(texts)

                    return tool_func

                model_cls = make_pydantic_model(input_schema)

                lc_tool = StructuredTool(
                    name=name,
                    description=description,
                    coroutine=create_tool_func(name),
                    args_schema=model_cls,
                    func=lambda **kwargs: "",  # Dummy sync fallback
                )
                lc_tools.append(lc_tool)

            self._cached_tools = lc_tools
            return lc_tools

    async def warm_up(self) -> None:
        """Pre-fetches tools and populates the cache."""
        await self.get_tools()

    def clear_cache(self) -> None:
        """Clears the cached tools list to force re-discovery on next access."""
        self._cached_tools = None
