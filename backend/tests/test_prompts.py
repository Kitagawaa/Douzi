from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.prompts import AFTER_SALES_EXTRACT_PROMPT, CUSTOMER_SERVICE_PROMPT


def test_customer_service_prompt_expands_history_messages() -> None:
    history = [
        HumanMessage("你好"),
        AIMessage("您好，请问有什么可以帮助您？"),
        HumanMessage("我想申请退款"),
    ]

    messages = CUSTOMER_SERVICE_PROMPT.format_messages(history=history)

    assert isinstance(messages[0], SystemMessage)
    assert "豆子客服" in messages[0].content
    assert messages[1:] == history


def test_after_sales_extract_prompt_includes_user_text() -> None:
    messages = AFTER_SALES_EXTRACT_PROMPT.format_messages(text="我要退款")

    assert isinstance(messages[0], SystemMessage)
    assert messages[1] == HumanMessage("我要退款")
