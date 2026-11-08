import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.common.config import settings
from app.core import memory


def test_trim_history_counts_chinese_at_1_2_characters_per_token() -> None:
    # 120 个字约占 100 token，不能按旧口径误算成 30 token 后留在窗口里。
    message = HumanMessage("中" * 120)

    assert memory.trim_history([message], max_tokens=50) == []


def test_tool_estimate_counts_chinese_characters_without_unicode_expansion():
    chinese = {"type": "function", "function": {
        "name": "lookup", "description": "中" * 120,
        "parameters": {"type": "object", "properties": {}},
    }}
    english = {"type": "function", "function": {
        "name": "lookup", "description": "x" * 120,
        "parameters": {"type": "object", "properties": {}},
    }}
    assert memory.count_tokens([], tools=[chinese]) == memory.count_tokens([], tools=[english])
    assert memory.count_tokens([], tools=[chinese]) >= 100


def test_trim_history_keeps_recent_complete_message() -> None:
    latest_message = HumanMessage("这是最近的问题")
    messages = [
        HumanMessage("很久以前的问题 " * 100),
        AIMessage("很久以前的回答 " * 100),
        latest_message,
    ]

    result = memory.trim_history(messages, max_tokens=20)

    assert result == [latest_message]


@pytest.mark.parametrize("window", [28_000, 32_768, 100_000])
def test_history_limit_is_fixed_and_independent_of_model_window(monkeypatch, window):
    monkeypatch.setattr(settings, "model_context_window", window)
    messages = [
        HumanMessage("旧" * 1200), AIMessage("旧答" * 600),
        HumanMessage("新" * 1200), AIMessage("新答" * 600),
    ]
    state = {"messages": messages}

    # 两轮合计略超 4000 token；窗口配置变化不改变历史额度。
    assert memory.history_for_model(state, len(messages)) == messages[2:]
