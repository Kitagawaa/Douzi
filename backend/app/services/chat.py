from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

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


class ChatEvent(TypedDict, total=False):
    """一次聊天过程中产生的事件。"""

    event: Literal["conversation", "tool", "citations", "delta", "actions", "done"]
    conversation_id: int
    name: str
    label: str
    text: str
    items: list[Citation] | list[SuggestedAction]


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
    config = {
        "configurable": {"thread_id": f"conversation:{conversation.id}"},
        "recursion_limit": 40,
    }
    snapshot = await graph.aget_state(config)
    history = []
    if not snapshot.values:
        # 首次进入或进程重启后才回载历史；已有存档时只追加本轮用户消息。
        stored_messages = await conversation_repository.list_messages(conversation.id)
        history = trim_history(_to_chat_history(stored_messages))
    state = initial_turn_state(
        user_id=user_id, conversation_id=conversation.id, message=message, history=history,
    )
    completed = False
    try:
        await conversation_repository.add_message(conversation.id, "user", message)
        yield {"event": "conversation", "conversation_id": conversation.id}

        # 汇集用户看到的全部文字，包含查询说明和最终答复，保证刷新后内容一致。
        answer_parts = []
        # 内部事件只用于保存审计与答案，其余事件沿用现有 SSE 协议。
        async with aclosing(stream_graph(state, graph=graph, config=config)) as events:
            async for event in events:
                kind = event["event"]
                if kind == "assistant_tool_calls":
                    ai_message = event["message"]
                    await conversation_repository.add_message(
                        conversation.id, "assistant", ai_message.content or None,
                        tool_calls=ai_message.tool_calls,
                    )
                elif kind == "tool_result":
                    tool_message = event["message"]
                    await conversation_repository.add_message(
                        conversation.id, "tool", tool_message.content,
                        tool_call_id=tool_message.tool_call_id,
                    )
                elif kind == "answer":
                    # 图成功结束才保存完整答案；保存失败时不会继续发送 done。
                    await conversation_repository.add_message(
                        conversation.id, "assistant", "".join(answer_parts),
                    )
                else:
                    if kind == "done":
                        completed = True
                    if kind == "delta":
                        answer_parts.append(event["text"])
                    yield event
    finally:
        # 未成功保存、生成失败或断连时不沿用半轮状态，下次从消息表重新载入。
        if not completed:
            await checkpointer.adelete_thread(config["configurable"]["thread_id"])
