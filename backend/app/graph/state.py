"""定义客服流程的共享状态，为每轮请求初始化数据。

校验输入、复制历史消息，并重置本轮意图、检索证据、回复、动作与执行记录。
"""

from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from app.core.citations import Citation
from app.knowledge_base.retrieval import RetrievalResult


Intent = Literal["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他"]
Route = Literal["knowledge", "refund_flow", "business", "complaint", "chitchat"]
OrderQuery = Literal["direct", "select", "list"]


class SuggestedAction(TypedDict):
    type: Literal["transfer_human", "create_ticket"]
    draft: NotRequired[dict]  # 表单预填的工单类型、订单号和问题描述。


class TraceEntry(TypedDict):
    node: str
    outcome: str


class ConversationState(TypedDict):
    user_id: str
    conversation_id: int | None
    turn_id: NotRequired[int]  # 原始用户消息编号，暂停恢复沿用。
    messages: Annotated[list[BaseMessage], add_messages]
    summary: NotRequired[str]
    summary_upto_msg_id: NotRequired[int]
    layer1_from_msg_id: NotRequired[int]
    resolved_query: str
    intent: Intent | None
    intent_confidence: float | None  # 本轮意图判断的把握；None 表示尚未分类。
    ticket_requested: NotRequired[bool]  # 建单追问期间保留，完成或取消后清除。
    order_query: NotRequired[OrderQuery]  # 直接查询、先选单或只列出订单。
    route: Route | None
    order_id: str | None  # 本轮用户选中的模拟订单。
    order_data: dict | None  # 选单后取得的订单事实，不推测退款原因或商品状态。
    retrieval_result: RetrievalResult | None  # 本轮检索证据、分数与门槛，供证据闸和 Agent 使用。
    evidence_sufficient: bool | None  # None 表示尚未判断；业务类不经过此判断。
    self_check_reason: str | None  # 仅自评未通过时保存原因，供兜底入池。
    agent_steps: int  # 本轮 Agent 模型调用次数，不是工具数量。
    tokens_used: int  # 本轮 Agent 累计用量，仅统计，不作为停止条件。
    token_usage_estimated: bool  # 有任意一次缺失供应商 usage 时标记为估算。
    agent_stop_reason: Literal["step_limit", "context_limit", "output_limit"] | None
    citations: list[Citation]  # 本轮来源快照，预检索与后续 FAQ 共用编号。
    answer: str
    suggested_actions: list[SuggestedAction]
    trace: list[TraceEntry]


def initial_turn_state(
    *,
    user_id: str,
    conversation_id: int | None,
    message: str,
    history: Sequence[BaseMessage] = (),
) -> ConversationState:
    """生成本轮输入更新：消息交给 reducer 追加，其他本轮字段覆盖重置。"""
    if not user_id.strip():
        raise ValueError("用户标识不能为空。")
    if not message.strip():
        raise ValueError("用户问题不能为空。")
    if conversation_id is not None and (
        type(conversation_id) is not int or conversation_id <= 0
    ):
        raise ValueError("会话编号必须为正整数。")

    return {
        "user_id": user_id,
        "conversation_id": conversation_id,
        # 只在没有检查点时传入历史；有存档时 history 为空，仅追加新问题。
        # 复制对象，避免消息合并补充 ID 时修改调用方数据。
        "messages": [*deepcopy(history), HumanMessage(message)],
        "resolved_query": "",
        "intent": None,
        "intent_confidence": None,
        "route": None,
        "order_id": None,
        "order_data": None,
        "retrieval_result": None,
        "evidence_sufficient": None,
        "self_check_reason": None,
        "agent_steps": 0,
        "tokens_used": 0,
        "token_usage_estimated": False,
        "agent_stop_reason": None,
        "citations": [],
        "answer": "",
        "suggested_actions": [],
        "trace": [],
    }
