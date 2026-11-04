"""集中注册允许模型调用的工具，并保存各工具的后端执行配置。"""

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool

from app.tools.builtin.orders import query_order, query_product
from app.tools.builtin.logistics import query_logistics
from app.tools.builtin.knowledge import query_faq
from app.tools.builtin.tickets import create_ticket, transfer_human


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
register(query_logistics, "查询物流")
register(query_faq, "查询知识库", timeout=30.0, max_retries=0)
# 此工具只提供表单入口，没有数据库写入。
register(create_ticket, "提供工单入口", max_retries=0)
register(transfer_human, "提供转人工入口", max_retries=0)


def get_tool_spec(name: str) -> ToolSpec | None:
    """按模型返回的工具名称查找配置；未注册的名称返回 None。"""
    return _registry.get(name)


def get_all_tools() -> list[BaseTool]:
    """返回全部 LangChain 工具，供 Agent 绑定到首次模型调用。"""
    return [spec.tool for spec in _registry.values()]
