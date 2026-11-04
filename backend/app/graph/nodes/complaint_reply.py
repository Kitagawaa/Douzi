"""投诉与人工请求回复节点，提供固定安抚与转人工、建工单两个独立建议，不执行操作。"""

from langchain_core.messages import AIMessage

from app.graph.state import ConversationState


COMPLAINT_REPLY = "您好，您可以选择转人工客服，或创建工单反馈问题。"


def complaint_reply(state: ConversationState) -> dict:
    # 只返回本轮新增消息，交给 messages 的 reducer 合并历史。
    return {
        "route": "complaint",
        "answer": COMPLAINT_REPLY,
        "messages": [AIMessage(COMPLAINT_REPLY)],
        "suggested_actions": [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {
            "ticket_type": "咨询" if state["intent"] == "人工" else "投诉",
            "description": state["resolved_query"] or state["messages"][-1].content,
        }}],
        "trace": [*state["trace"], {"node": "complaint_reply", "outcome": "reply"}],
    }
