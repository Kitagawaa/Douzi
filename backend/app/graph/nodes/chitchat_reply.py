"""为闲聊返回客服介绍，为其他意图引导用户具体描述购物相关需求。"""

from langchain_core.messages import AIMessage

from app.graph.state import ConversationState


CHITCHAT_REPLY = "您好，我是豆子客服，可以帮您解答商品、订单、物流和售后相关问题。"
OTHER_REPLY = "我可以帮助您处理商品、订单、物流和售后问题，请具体描述您的需求。"


def chitchat_reply(state: ConversationState) -> dict:
    # 两类意图都使用固定回复；其他意图需要引导用户说明业务需求。
    answer = OTHER_REPLY if state.get("intent") == "其他" else CHITCHAT_REPLY
    return {
        "route": "chitchat",
        "answer": answer,
        "messages": [AIMessage(answer)],
        # 当前回复没有建议动作，显式覆盖可能残留的旧建议。
        "suggested_actions": [],
        "trace": [*state["trace"], {"node": "chitchat_reply", "outcome": "reply"}],
    }
