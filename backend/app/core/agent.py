from collections.abc import AsyncIterator
from typing import Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.tools.business import query_logistics


class AgentEvent(TypedDict, total=False):
    """Agent 向接口层发出的事件。"""

    event: Literal["tool", "delta", "done"]
    name: str
    label: str
    text: str


async def stream_agent_reply(
    model: BaseChatModel,
    messages: list[BaseMessage],
) -> AsyncIterator[AgentEvent]:
    """执行一次工具选择，并流式生成最终回答。"""
    model_with_tools = model.bind_tools(
        [query_logistics],
        parallel_tool_calls=False, # 表示不允许模型一次申请多个并行工具。
    )
    # 让模型判断是否调用工具
    ai_message = await model_with_tools.ainvoke(messages)

    if not ai_message.tool_calls:
        if ai_message.text:
            yield {"event": "delta", "text": ai_message.text}
        yield {"event": "done"}
        return

    tool_call = ai_message.tool_calls[0]
    yield {
        "event": "tool",
        "name": tool_call["name"],
        "label": "查询物流",
    }

    tool_message = await query_logistics.ainvoke(tool_call)
    final_messages = [*messages, ai_message, tool_message]

    async for chunk in model.astream(final_messages):
        if text := chunk.text:
            yield {"event": "delta", "text": text}

    yield {"event": "done"}
