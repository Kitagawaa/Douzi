"""闲聊回复节点，返回固定介绍话术并清空动作建议，不调用模型或工具。"""

from langchain_core.messages import AIMessage

from app.graph.state import ConversationState


CHITCHAT_REPLY = "您好，我是豆子客服，可以帮您解答商品、订单、物流和售后相关问题。"


def chitchat_reply(state: ConversationState) -> dict:
    return {
        "route": "chitchat",
        "answer": CHITCHAT_REPLY,
        "messages": [AIMessage(CHITCHAT_REPLY)],
        # 当前回复没有建议动作，显式覆盖可能残留的旧建议。
        "suggested_actions": [],
        "trace": [*state["trace"], {"node": "chitchat_reply", "outcome": "reply"}],
    }
