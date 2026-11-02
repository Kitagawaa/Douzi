"""定义客服流程的共享状态，为每轮请求初始化数据。

校验输入、复制历史消息，并重置本轮意图、检索证据、回复、动作与执行记录。
"""

from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from app.core.citations import Citation
from app.knowledge_base.retrieval import RetrievalResult


Intent = Literal["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊"]
Route = Literal["knowledge", "business", "complaint", "chitchat"]


class SuggestedAction(TypedDict):
    type: Literal["transfer_human", "create_ticket"]


class TraceEntry(TypedDict):
    node: str
    outcome: str


class ConversationState(TypedDict):
    user_id: str
    conversation_id: int | None
    messages: Annotated[list[BaseMessage], add_messages]
    resolved_query: str
    intent: Intent | None
    route: Route | None
    retrieval_result: RetrievalResult | None  # 本轮检索证据、分数与门槛，供证据闸和 Agent 使用。
    evidence_sufficient: bool | None  # None 表示尚未判断；业务类不经过此判断。
    agent_steps: int  # 本轮 Agent 模型调用次数，不是工具数量。
    tokens_used: int  # Agent 累计输入与输出用量。
    token_usage_estimated: bool  # 有任意一次缺失供应商 usage 时标记为估算。
    agent_stop_reason: Literal["step_limit", "token_limit", "output_limit"] | None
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
        "route": None,
        "retrieval_result": None,
        "evidence_sufficient": None,
        "agent_steps": 0,
        "tokens_used": 0,
        "token_usage_estimated": False,
        "agent_stop_reason": None,
        "citations": [],
        "answer": "",
        "suggested_actions": [],
        "trace": [],
    }
