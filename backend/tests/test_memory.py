from langchain_core.messages import AIMessage, HumanMessage

from app.core import memory


def test_trim_history_keeps_recent_complete_message() -> None:
    latest_message = HumanMessage("这是最近的问题")
    messages = [
        HumanMessage("很久以前的问题 " * 100),
        AIMessage("很久以前的回答 " * 100),
        latest_message,
    ]

    result = memory.trim_history(messages, max_tokens=20)

    assert result == [latest_message]
