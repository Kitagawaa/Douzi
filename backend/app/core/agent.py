from collections.abc import AsyncIterator
from typing import Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.core.citations import Citation, prepare_citations
from app.tools.engine import execute_tool_calls
from app.tools.registry import get_all_tools, get_tool_spec


class AgentEvent(TypedDict, total=False):
    """Agent 向聊天服务发出的事件。"""

    event: Literal[
        "assistant_tool_calls",
        "tool",
        "tool_result",
        "citations",
        "delta",
        "done",
    ]
    name: str
    label: str
    text: str
    items: list[Citation]
    message: AIMessage | ToolMessage


async def stream_agent_reply(
    model: BaseChatModel,
    messages: list[BaseMessage],
) -> AsyncIterator[AgentEvent]:
    """执行一次工具选择，并流式生成最终回答。"""
    # 旧入口只处理查询；工单和转人工按钮由 Workflow 的工具节点处理。
    model_with_tools = model.bind_tools([tool for tool in get_all_tools() if tool.name not in ("create_ticket", "transfer_human")])
    # 让模型判断是否调用工具
    ai_message = await model_with_tools.ainvoke(messages)

    if not ai_message.tool_calls:
        if ai_message.text:
            yield {"event": "delta", "text": ai_message.text}
        yield {"event": "done"}
        return

    # 交给上层保存模型发出的完整工具调用申请。
    yield {"event": "assistant_tool_calls", "message": ai_message}

    for tool_call in ai_message.tool_calls:
        # 获取目标工具的相关配置
        spec = get_tool_spec(tool_call["name"])
        yield {
            "event": "tool",
            "name": tool_call["name"],
            "label": spec.label if spec else "未知工具",
        }
    # 异步执行工具调用
    tool_runs = await execute_tool_calls(ai_message.tool_calls)
    # 本轮统一编号，入库、模型证据和前端来源共用同一份快照。
    tool_runs, citations = prepare_citations(tool_runs)
    tool_messages = [run.tool_message for run in tool_runs]
    for tool_message in tool_messages:
        # 交给上层保存每个工具调用对应的执行结果。
        yield {"event": "tool_result", "message": tool_message}
    if citations:
        yield {"event": "citations", "items": citations}
    final_messages = [*messages, ai_message, *tool_messages]

    async for chunk in model.astream(final_messages):
        if text := chunk.text:
            yield {"event": "delta", "text": text}

    yield {"event": "done"}
