"""使用独立事务保存工具审计，写入异常交给执行引擎处理。"""

from app.db.models import ToolAuditLog
from app.db.session import get_session


async def add_call(
    *, conversation_id: int | None, tool_call_id: str | None, tool_name: str,
    tool_source: str | None, mcp_server: str | None, arguments: dict | None,
    result_summary: str | None, status: str, error_message: str | None,
    retry_count: int, duration_ms: int,
) -> None:
    """一次调用写一条，不共享工具执行或聊天保存使用的事务。"""
    async with get_session() as session:
        session.add(ToolAuditLog(
            conversation_id=conversation_id, tool_call_id=tool_call_id, tool_name=tool_name,
            tool_source=tool_source, mcp_server=mcp_server, arguments=arguments,
            result_summary=result_summary[:2000] if result_summary is not None else None,
            status=status, error_message=error_message[:512] if error_message is not None else None,
            retry_count=retry_count, duration_ms=duration_ms,
        ))
