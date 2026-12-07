"""集中注册允许模型调用的工具，并保存各工具的后端执行配置。"""

import logging
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool

from app.tools.builtin.orders import query_order, query_product
from app.tools.builtin.knowledge import query_faq
from app.tools.builtin.tickets import create_ticket, show_ticket_form, transfer_human
from app.common.config import settings
from app.tools import mcp_client


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    """工具描述及执行策略。"""

    name: str
    description: str
    json_schema: dict[str, Any]
    tool: BaseTool
    label: str
    permission: Literal["read", "write"] = "read"
    timeout: float = 5.0
    max_retries: int = 1
    source: Literal["builtin", "mcp"] = "builtin"
    mcp_server: str | None = None


# 工具列表
_registry: dict[str, ToolSpec] = {}


def register(
    tool: BaseTool,
    label: str,
    *,
    permission: Literal["read", "write"] = "read",
    timeout: float = 5.0,
    max_retries: int = 1,
) -> None:
    """检查重名、创建工具配置并保存到注册表。"""
    # 1. 检查重名。
    name = tool.name
    if name in _registry:
        raise ValueError(f"工具名称重复注册：{name}")

    # 2. 创建配置；tool_call_schema 只包含模型可见参数。
    spec = ToolSpec(
        name=name,
        description=tool.description,
        json_schema=tool.tool_call_schema.model_json_schema(),
        tool=tool,
        label=label,
        permission=permission,
        timeout=timeout,
        max_retries=max_retries,
    )

    # 3. 保存到注册表。
    _registry[name] = spec


# 内置工具白名单。
register(query_order, "查询订单")
register(query_product, "查询商品")
register(query_faq, "查询知识库", timeout=30.0, max_retries=0)
# 此工具只提供表单入口，没有数据库写入。
register(show_ticket_form, "提供工单入口", max_retries=0)
register(create_ticket, "创建工单", permission="write", max_retries=0)
register(transfer_human, "提供转人工入口", max_retries=0)


def get_tool_spec(name: str) -> ToolSpec | None:
    """按模型返回的工具名称查找配置；未注册的名称返回 None。"""
    return _registry.get(name)


def get_all_tools() -> list[BaseTool]:
    """返回全部 LangChain 工具，供 Agent 绑定到首次模型调用。"""
    return [spec.tool for spec in _registry.values()]


async def get_all_specs() -> dict[str, ToolSpec]:
    """合并本轮清单；各轮独立保存，避免并发聊天互相覆盖。"""
    specs = dict(_registry)
    labels = {
        "query_logistics": "查询物流",
        "query_warranty": "查询在保状态",
        "query_return_status": "查询退货进度",
    }
    for server, tools in (await mcp_client.fetch_mcp_tools()).items():
        for tool in tools:
            if tool.name in specs:
                logger.warning("跳过重名 MCP 工具 server=%s tool=%s", server, tool.name)
                continue
            # MCP 参数定义直接是字典，内置工具则使用参数模型。
            schema = tool.tool_call_schema
            if not isinstance(schema, dict):
                schema = schema.model_json_schema()
            specs[tool.name] = ToolSpec(
                name=tool.name, description=tool.description, json_schema=schema,
                tool=tool, label=labels.get(tool.name, tool.name),
                # 两个自建 MCP 服务只提供查询，写权限单独登记在内置建单工具上。
                permission="read", timeout=settings.mcp_tool_timeout,
                source="mcp", mcp_server=server,
            )
    return specs
