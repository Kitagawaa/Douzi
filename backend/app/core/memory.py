from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import (
    count_tokens_approximately,
    trim_messages,
)


def trim_history(
    messages: list[BaseMessage],
    max_tokens: int = 2000,
) -> list[BaseMessage]:
    """保留 Token 预算内最近的完整对话消息。"""
    return trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=max_tokens,
        start_on="human",
        allow_partial=False,
    )


class SessionStore:
    """按会话编号在内存中保存消息。"""

    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}

    def get(self, session_id: str) -> list[BaseMessage]:
        """获取一份会话历史副本。"""
        return list(self._sessions.get(session_id, []))

    def append(self, session_id: str, message: BaseMessage) -> None:
        """向会话末尾添加一条消息。"""
        self._sessions.setdefault(session_id, []).append(message)

    def clear(self, session_id: str) -> None:
        """清空指定会话。"""
        self._sessions.pop(session_id, None)
