import json
from math import ceil

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.messages.utils import (
    count_tokens_approximately,
    trim_messages,
)
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.common.config import settings


def count_tokens(messages: list[BaseMessage], *, tools=None) -> int:
    """按字符数估算消息和工具开销；中文保留原样，避免转义放大计数。"""
    tokens = count_tokens_approximately(messages, chars_per_token=settings.chars_per_token)
    if tools:
        definitions = [convert_to_openai_tool(tool) for tool in tools]
        text = json.dumps(definitions, ensure_ascii=False)
        tokens += ceil(len(text) / settings.chars_per_token)
    return tokens


def trim_history(
    messages: list[BaseMessage],
    max_tokens: int | None = None,
) -> list[BaseMessage]:
    """生成供模型使用的近期历史副本，不裁掉 State 中的原始记录。"""
    if max_tokens is None:
        max_tokens = settings.recent_history_max_tokens + settings.middle_history_max_tokens
    if max_tokens <= 0:
        return []
    return trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens,
        max_tokens=max_tokens,
        start_on="human",
        allow_partial=False,
    )


def split_history(
    messages: list[BaseMessage], summary_upto: int, layer1_from: int,
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """取可回放的对话正文，分别返回截短的中间层和原文最近层。"""
    middle, recent = [], []
    message_id = 0
    for message in messages:
        # 刚生成的答复未带数据库 ID，沿用同轮用户消息的分层位置。
        if message.id and message.id.startswith("db-") and message.id[3:].isdecimal():
            message_id = int(message.id[3:])
        if summary_upto and message_id <= summary_upto:
            continue
        if not isinstance(message, (HumanMessage, AIMessage)) or not isinstance(message.content, str):
            continue
        if not message.content.strip():
            continue
        if isinstance(message, AIMessage) and (message.tool_calls or message.invalid_tool_calls):
            continue
        if layer1_from and message_id <= layer1_from:
            if isinstance(message, AIMessage) and len(message.content) > 60:
                message = message.model_copy(update={"content": message.content[:60] + "…（略）"})
            middle.append(message)
        else:
            recent.append(message)
    return middle, recent


def history_for_model(
    state, end: int, *, max_messages: int | None = None, max_tokens: int | None = None,
) -> list[BaseMessage]:
    """按分层边界准备本次模型输入，最后保留预算内的近期历史。"""
    middle, recent = split_history(
        state["messages"][:end], state.get("summary_upto_msg_id") or 0,
        state.get("layer1_from_msg_id") or 0,
    )
    history = middle + recent
    budget = settings.recent_history_max_tokens + settings.middle_history_max_tokens
    if max_tokens is not None:
        budget = min(budget, max_tokens)
    return trim_history(history if max_messages is None else history[-max_messages:], budget)


def next_recent_boundary(recent: list[BaseMessage], boundary: int, recent_budget: int) -> int:
    """从最新的完整轮次往前留，返回需要降级的最后一条答复 ID。"""
    turns = []
    start = 0
    for index, message in enumerate(recent):
        if isinstance(message, AIMessage):
            turns.append(recent[start:index + 1])
            start = index + 1

    remaining = recent_budget
    for turn in reversed(turns):
        remaining -= count_tokens(turn)
        if remaining < 0:
            return int(turn[-1].id[3:])
    return boundary
