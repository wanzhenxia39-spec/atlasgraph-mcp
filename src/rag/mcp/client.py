"""MCP communication only. The CLI delegates questions to AtlasMCPWorkflow."""

import asyncio
import json
from contextlib import AsyncExitStack
from typing import Any

import anyio
import httpx
from mcp import ClientSession, types
from mcp.client.sse import sse_client

from rag.harness.network import authorize
from rag.utils.config import rag_config as config


class MCPClient:
    def __init__(self) -> None:
        self.session: ClientSession | None = None
        self.exit_stack = AsyncExitStack()
        self.endpoint: str | None = None

    async def connect_to_server(self, endpoint: str) -> None:
        if self.session is not None:
            raise RuntimeError("已连接 MCP Server，请先关闭当前会话")
        authorize(config.harness.sandbox, endpoint)

        def http_client(**kwargs):
            return httpx.AsyncClient(**kwargs, trust_env=False, follow_redirects=False)

        try:
            async with asyncio.timeout(30):
                streams = await self.exit_stack.enter_async_context(
                    sse_client(url=endpoint, httpx_client_factory=http_client)
                )
                session = await self.exit_stack.enter_async_context(
                    ClientSession(*streams)
                )
                await session.initialize()
                self.session = session
                self.endpoint = endpoint
        except BaseException:
            await self.cleanup()
            raise

    def _session(self) -> ClientSession:
        if self.session is None:
            raise RuntimeError("请先建立 MCP 会话")
        return self.session

    async def list_tools(self) -> list[dict]:
        page = await self._session().list_tools()
        tools = []
        cursors = set()
        while True:
            tools.extend(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.inputSchema,
                }
                for tool in page.tools
            )
            if not page.nextCursor:
                return tools
            if page.nextCursor in cursors:
                raise RuntimeError("MCP 工具清单分页游标重复")
            cursors.add(page.nextCursor)
            page = await self._session().list_tools(cursor=page.nextCursor)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict:
        session = self._session()
        # mcp 1.26 allocates this ID synchronously before send_request's first await.
        request_id = session._request_id
        try:
            result = await session.call_tool(name, arguments)
        except asyncio.CancelledError:
            notice = types.CancelledNotification(
                params=types.CancelledNotificationParams(
                    requestId=request_id, reason="Host cancelled"
                )
            )
            with anyio.move_on_after(1, shield=True):
                try:
                    await session.send_notification(types.ClientNotification(notice))
                except (
                    anyio.BrokenResourceError,
                    anyio.ClosedResourceError,
                    RuntimeError,
                ):
                    pass
            raise
        text = "".join(block.text for block in result.content if block.type == "text")
        if result.isError:
            raise RuntimeError(f"{name} 调用失败：{text[:500]}")
        payload = result.structuredContent
        if payload is None:
            payload = json.loads(text)
        if not isinstance(payload, dict):
            raise TypeError(f"{name} 未返回结构化对象")
        return payload

    async def cleanup(self) -> None:
        self.session = None
        self.endpoint = None
        await self.exit_stack.aclose()


if __name__ == "__main__":
    from rag.agent.atlas_mcp_workflow import cli

    asyncio.run(cli())
