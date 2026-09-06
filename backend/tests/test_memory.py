from langchain_core.messages import AIMessage, HumanMessage

from app.core import memory
from app.core.memory import SessionStore


def test_session_store() -> None:
    store = SessionStore()
    user_message = HumanMessage("你好")
    ai_message = AIMessage("你好，有什么可以帮助你？")

    store.append("session-1", user_message)
    store.append("session-1", ai_message)
    assert store.get("session-1") == [user_message, ai_message]

    store.clear("session-1")
    assert store.get("session-1") == []


def test_trim_history_keeps_recent_complete_message() -> None:
    latest_message = HumanMessage("这是最近的问题")
    messages = [
        HumanMessage("很久以前的问题 " * 100),
        AIMessage("很久以前的回答 " * 100),
        latest_message,
    ]

    result = memory.trim_history(messages, max_tokens=20)

    assert result == [latest_message]
