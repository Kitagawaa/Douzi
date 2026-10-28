from collections.abc import AsyncIterator
import logging
from typing import Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.core.agent import stream_agent_reply
from app.core.citations import Citation
from app.core.memory import trim_history
from app.core.prompts import CUSTOMER_SERVICE_PROMPT
from app.db import conversation_repository, low_confidence_repository
from app.db.models import Message


logger = logging.getLogger(__name__)


class ChatEvent(TypedDict, total=False):
    """一次聊天过程中产生的事件。"""

    event: Literal["conversation", "tool", "citations", "delta", "done"]
    conversation_id: int
    name: str
    label: str
    text: str
    items: list[Citation]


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
    stored_messages = await conversation_repository.list_messages(conversation.id)
    history = trim_history([
        *_to_chat_history(stored_messages),
        HumanMessage(message),
    ])
    model_messages = CUSTOMER_SERVICE_PROMPT.format_messages(history=history)
    await conversation_repository.add_message(conversation.id, "user", message)

    yield {"event": "conversation", "conversation_id": conversation.id}

    answer_parts: list[str] = []
    async for event in stream_agent_reply(model, model_messages):
        if event["event"] == "assistant_tool_calls":
            ai_message = event["message"]
            await conversation_repository.add_message(
                conversation.id,
                "assistant",
                ai_message.content or None,
                tool_calls=ai_message.tool_calls,
            )
            continue
        if event["event"] == "tool_result":
            tool_message = event["message"]
            await conversation_repository.add_message(
                conversation.id,
                "tool",
                tool_message.content,
                tool_call_id=tool_message.tool_call_id,
            )
            if tool_message.name == "query_faq" and tool_message.status == "success":
                diagnostic = (tool_message.artifact or {}).get("low_confidence")
                if diagnostic:
                    try:
                        # 原话取自本次用户输入，不使用模型填写的 FAQ keyword。
                        await low_confidence_repository.add_question(
                            conversation_id=conversation.id, raw_question=message,
                            reason=diagnostic["reason"], top_score=diagnostic["top_score"],
                            threshold=diagnostic["threshold"],
                            retrieved_chunks=diagnostic["retrieved_chunks"],
                        )
                    except Exception as exc:
                        # 记录失败不影响回复；日志不包含用户原话、证据或 SQL 参数。
                        logger.warning(
                            "低置信度问题写入失败 conversation_id=%s tool_call_id=%s error_type=%s",
                            conversation.id, tool_message.tool_call_id, type(exc).__name__,
                        )
            continue
        if event["event"] == "delta":
            answer_parts.append(event["text"])
        elif event["event"] == "done":
            await conversation_repository.add_message(
                conversation.id,
                "assistant",
                "".join(answer_parts),
            )
        yield event
