from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.prompts import AFTER_SALES_EXTRACT_PROMPT
from app.graph.nodes.agent_llm import AGENT_SYSTEM_PROMPT, prepare_agent_context
from app.graph.state import initial_turn_state


def test_customer_service_prompt_expands_history_messages() -> None:
    history = [
        HumanMessage("你好"),
        AIMessage("您好，请问有什么可以帮助您？"),
        HumanMessage("我想查询订单"),
    ]

    state = initial_turn_state(
        user_id="test-user", conversation_id=None,
        message=history[-1].content, history=history[:-1],
    )
    state["intent"] = "订单"
    messages, _, _, _ = prepare_agent_context(state)

    assert isinstance(messages[0], SystemMessage)
    assert "豆子客服" in messages[0].content
    assert messages[1:] == history


def test_after_sales_extract_prompt_includes_user_text() -> None:
    messages = AFTER_SALES_EXTRACT_PROMPT.format_messages(text="我要退款")

    assert isinstance(messages[0], SystemMessage)
    assert messages[1] == HumanMessage("我要退款")


def test_customer_service_prompt_includes_logistics_tool_rules() -> None:
    system_prompt = AGENT_SYSTEM_PROMPT

    assert "使用物流查询工具 query_logistics" in system_prompt
    assert "缺少订单号时，先向用户询问订单号，不要猜测" in system_prompt
    assert "只能依据工具结果回答，不得编造工具没有提供的信息" in system_prompt
    assert "Mock" in system_prompt
    assert "不代表真实物流状态" in system_prompt
    assert "当前无法查询真实订单或物流信息" not in system_prompt


def test_customer_service_prompt_routes_each_query_type_to_the_right_tool() -> None:
    system_prompt = AGENT_SYSTEM_PROMPT

    assert "订单状态、金额、下单时间和商品名时，使用 query_order" in system_prompt
    assert "商品价格和库存时，使用 query_product" in system_prompt
    assert "物流状态、当前位置和时间线时，使用物流查询工具 query_logistics" in system_prompt
    assert "缺少商品名时先询问，不要猜测" in system_prompt
    assert "工具返回失败时如实说明查询失败" in system_prompt


def test_model_specifications_use_knowledge():
    assert "型号参数、商品规格" in AGENT_SYSTEM_PROMPT
