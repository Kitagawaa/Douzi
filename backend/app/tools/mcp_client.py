"""连接业务 MCP 服务，返回按服务名称分组的 LangChain 工具。"""

import asyncio
import logging

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.common.config import settings


logger = logging.getLogger(__name__)


async def fetch_mcp_tools() -> dict[str, list[BaseTool]]:
    """每轮重新发现工具；连接失败时本轮继续使用其余工具。"""
    connections = {
        "logistics": {"transport": "http", "url": settings.mcp_logistics_url},
        "aftersales": {"transport": "http", "url": settings.mcp_aftersales_url},
    }
    client = MultiServerMCPClient(connections)
    tools_by_server = {}
    # 分别发现，某个服务超时或断开时保留其他服务的工具。
    for server in connections:
        try:
            tools_by_server[server] = await asyncio.wait_for(
                client.get_tools(server_name=server),
                timeout=settings.mcp_discovery_timeout,
            )
        except Exception as exc:
            logger.warning("MCP 工具发现失败 server=%s error_type=%s", server, type(exc).__name__)
    return tools_by_server
