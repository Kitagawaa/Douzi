import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime
from typing import Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command

from app.core.citations import Citation
from app.core.memory import trim_history
from app.db import conversation_repository
from app.db.models import Message
from app.graph.build import build_graph
from app.graph.runtime import stream_graph
from app.graph.state import SuggestedAction, initial_turn_state


# 整个进程共用一个存档器；重启后清空，首次请求会从消息表恢复历史。
# State 中包含检索结果，仅显式允许这个现有数据类型反序列化。
checkpointer = InMemorySaver(serde=JsonPlusSerializer(
    allowed_msgpack_modules=[("app.knowledge_base.retrieval", "RetrievalResult")],
))
_active_threads: set[str] = set()
CHAT_RUN_TIMEOUT_SECONDS = 90  # 每次执行最多九十秒；选单暂停后连接结束，不计入等待时间。


class ChatStateError(ValueError):
    """选单状态不允许当前操作，可将原因直接展示给用户。"""


class ChatEvent(TypedDict, total=False):
    """一次聊天过程中产生的事件。"""

    event: Literal["conversation", "tool", "citations", "delta", "actions", "done", "interrupt", "order_selected"]
    conversation_id: int
    name: str
    label: str
    text: str
    items: list[Citation] | list[SuggestedAction]
    interrupt_id: str
    type: str
    orders: list[dict]
    expires_at: str
    order: dict


def _config(conversation_id: int) -> dict:
    return {"configurable": {"thread_id": f"conversation:{conversation_id}"}, "recursion_limit": 40}


@asynccontextmanager
async def _exclusive(config):
    """同一会话只运行一个请求，防止双击或多页同时推进图。"""
    key = config["configurable"]["thread_id"]
    if key in _active_threads:
        raise ChatStateError("当前会话正在处理，请稍后重试。")
    _active_threads.add(key)
    try:
        yield
    finally:
        _active_threads.discard(key)


def _to_chat_history(messages: list[Message]) -> list[HumanMessage | AIMessage]:
    """只回放用户消息和不含工具申请的最终回答。"""
    history: list[HumanMessage | AIMessage] = []
    for message in messages:
        if message.role == "user":
            history.append(HumanMessage(message.content or ""))
        elif message.role == "assistant" and message.content and not message.tool_calls:
            history.append(AIMessage(message.content))
    return history


async def stream_chat(
    user_id: str,
    conversation_id: int | None,
    message: str,
    model: BaseChatModel,
) -> AsyncIterator[ChatEvent]:
    """处理一次聊天，并依次返回会话、工具和回答事件。"""
    conversation = await conversation_repository.resolve_conversation(user_id, conversation_id)
    graph = build_graph(model, checkpointer=checkpointer)
    config = _config(conversation.id)
    async with _exclusive(config):
        snapshot = await graph.aget_state(config)
        if any(task.interrupts for task in snapshot.tasks):
            raise ChatStateError("请先选择订单继续，或点击“新对话”重新开始。")
        history = []
        if not snapshot.values:
            stored_messages = await conversation_repository.list_messages(conversation.id)
            history = trim_history(_to_chat_history(stored_messages))
        state = initial_turn_state(
            user_id=user_id, conversation_id=conversation.id, message=message, history=history,
        )
        await conversation_repository.add_message(conversation.id, "user", message)
        async with aclosing(_stream_turn(conversation.id, state, graph, config)) as events:
            async for event in events:
                yield event


async def stream_resume(
    user_id: str, conversation_id: int, interrupt_id: str, order_id: str, model: BaseChatModel,
) -> AsyncIterator[ChatEvent]:
    """校验选中的订单后恢复原图，不初始化新轮或再次识别意图。"""
    conversation = await conversation_repository.get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise PermissionError("无法访问该会话。")
    if conversation.status == "已结束":
        raise ChatStateError("会话已结束，请点击“新对话”重新开始。")
    graph = build_graph(model, checkpointer=checkpointer)
    config = _config(conversation_id)
    async with _exclusive(config):
        snapshot = await graph.aget_state(config)
        pending = next((item for task in snapshot.tasks for item in task.interrupts), None)
        if pending is None or pending.id != interrupt_id:
            raise ChatStateError("订单选择已失效，请点击“新对话”重新开始。")
        if datetime.fromisoformat(pending.value["expires_at"]) <= datetime.now(UTC):
            await checkpointer.adelete_thread(config["configurable"]["thread_id"])
            raise ChatStateError("订单选择已失效，请点击“新对话”重新开始。")
        order = next((item for item in pending.value["orders"] if item["order_id"] == order_id), None)
        if order is None:
            raise ChatStateError("请选择当前列表中的订单。")
        await conversation_repository.add_message(
            conversation_id, "user", f"已选择模拟订单 {order_id}：{order['product_name']}。",
        )
        await conversation_repository.touch_conversation(conversation_id)
        async with aclosing(_stream_turn(
            conversation_id, snapshot.values, graph, config, resume=Command(resume=order_id),
        )) as events:
            async for event in events:
                yield event


async def _stream_turn(conversation_id, state, graph, config, *, resume=None):
    """共用保存和事件转发；完成、正常暂停和执行失败分别处理。"""
    completed = False
    paused = False
    try:
        yield {"event": "conversation", "conversation_id": conversation_id}

        # 收集本次展示的文字，结束后统一保存为助手消息。
        answer_parts = []
        # 内部事件只用于保存审计与答案，其余事件沿用现有 SSE 协议。
        async with asyncio.timeout(CHAT_RUN_TIMEOUT_SECONDS), aclosing(
            stream_graph(state, graph=graph, config=config, resume=resume),
        ) as events:
            async for event in events:
                kind = event["event"]
                if kind == "assistant_tool_calls":
                    ai_message = event["message"]
                    await conversation_repository.add_message(
                        conversation_id, "assistant", ai_message.content or None,
                        tool_calls=ai_message.tool_calls,
                    )
                elif kind == "tool_result":
                    tool_message = event["message"]
                    await conversation_repository.add_message(
                        conversation_id, "tool", tool_message.content,
                        tool_call_id=tool_message.tool_call_id,
                    )
                elif kind == "answer":
                    # 图成功结束才保存完整答案；保存失败时不会继续发送 done。
                    await conversation_repository.add_message(
                        conversation_id, "assistant", "".join(answer_parts),
                    )
                else:
                    if kind == "done":
                        completed = True
                    if kind == "interrupt":
                        paused = True
                    if kind == "delta":
                        answer_parts.append(event["text"])
                    yield event
    finally:
        # 正常暂停保留检查点；其余失败或断连清理半轮状态，下次从消息表回载。
        if not completed and not paused:
            await checkpointer.adelete_thread(config["configurable"]["thread_id"])
