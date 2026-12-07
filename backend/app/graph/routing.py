"""按意图选择业务路径，再按知识证据判断选择 Agent 或兜底出口。

只读取已校验的意图；尚未分类或内部标签无效时抛错。
"""

from typing import Literal

from langchain_core.messages import AIMessage

from app.graph.state import ConversationState, Intent, Route


INTENT_TO_ROUTE: dict[Intent, Route] = {
    "商品咨询": "knowledge",
    "退款退货": "refund_flow",
    "订单": "business",
    "物流": "business",
    "售后": "refund_flow",
    "投诉": "complaint",
    "人工": "complaint",  # 意图区分记录，暂时共用相同的按钮回复。
    "闲聊": "chitchat",
    "其他": "chitchat",  # 共用固定回复节点，按意图选择不同文案。
}


def route_by_intent(state: ConversationState) -> Route:
    """查表选择出口，不修改状态或执行工具。"""
    intent = state.get("intent")
    if intent is None or intent not in INTENT_TO_ROUTE:
        raise ValueError("意图分类状态无效。")
    if state.get("ticket_requested"):
        return "business"
    return INTENT_TO_ROUTE[intent]


def route_after_classification(state: ConversationState) -> str:
    """订单和物流查询需要选择或展示订单时，进入共用的订单节点。"""
    route = route_by_intent(state)
    if route == "refund_flow" or (
        state["intent"] in ("订单", "物流") and not state.get("ticket_requested")
        and state.get("order_query") in ("select", "list")
    ):
        return "fetch_order"
    return route


def route_by_confidence(state: ConversationState) -> Literal["agent", "fallback"]:
    """知识证据充足时交给 Agent，不足时选择固定兜底。"""
    sufficient = state["evidence_sufficient"]
    if sufficient is True:
        return "agent"
    if sufficient is False:
        return "fallback"
    raise ValueError("请先执行知识证据判断。")


def route_after_retrieval(state: ConversationState) -> Literal["confidence_check", "agent_llm"]:
    """普通问答检查证据，订单售后交给 Agent 解释或追问。"""
    return "agent_llm" if state["route"] == "refund_flow" else "confidence_check"


def route_after_agent(state: ConversationState) -> Literal["agent_tools", "stop_reply", "end"]:
    """优先处理预算停止，否则按本轮模型是否申请工具选择下一步。"""
    if state["agent_stop_reason"] is not None:
        return "stop_reply"
    message = state["messages"][-1]
    if not isinstance(message, AIMessage):
        raise ValueError("请先执行 Agent 模型节点。")
    return "agent_tools" if message.tool_calls else "end"
