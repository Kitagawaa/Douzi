"""问题透传节点，为意图识别准备 resolved_query。

当前校验并原样透传最后一条用户文本、记录执行路径，尚不做正式指代消解。
"""

from langchain_core.messages import HumanMessage

from app.graph.state import ConversationState


def coref(state: ConversationState) -> dict:
    """先透传当前问题，保留指代消解节点的位置。"""
    # 本轮用户消息应在列表末尾；空列表交给下方校验处理。
    message = state["messages"][-1] if state["messages"] else None
    if (
        not isinstance(message, HumanMessage)
        or not isinstance(message.content, str)
        or not message.content.strip()
    ):
        raise ValueError("最后一条消息必须是非空的用户文本。")
    # 只返回需要更新的字段；接入图后由 LangGraph 合并回 State。
    return {
        "resolved_query": message.content,
        # * 展开原有记录，再追加本次记录；passthrough 表示原样透传。
        "trace": [*state["trace"], {"node": "coref", "outcome": "passthrough"}],
    }
