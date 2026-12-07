"""Agent 超限收尾节点，补齐未执行的工具结果并返回固定答复，不执行查询。"""

import json

from langchain_core.messages import AIMessage, ToolMessage

from app.graph.state import ConversationState


STOP_REPLY = "本次查询已达到处理上限，暂时无法继续。您可以联系人工客服，或缩小问题范围后再试。"


def stop_reply(state: ConversationState) -> dict:
    reason = state["agent_stop_reason"]
    if reason is None:
        raise ValueError("尚未触发 Agent 停止条件。")
    messages = []
    last = state["messages"][-1]
    if isinstance(last, AIMessage):
        ids = [call["id"] for call in last.tool_calls]
        if any(not call_id for call_id in ids) or len(set(ids)) != len(ids):
            raise ValueError("工具调用 ID 不能为空或重复。")
        # 工具没有执行，用错误结果闭合申请，避免历史留下悬空的 tool_call_id。
        messages.extend(ToolMessage(
            content=json.dumps({"ok": False, "error": {"code": "agent_stopped", "message": "本轮处理已停止。"}}, ensure_ascii=False),
            name=call["name"], tool_call_id=call["id"], status="error",
        ) for call in last.tool_calls)
    messages.append(AIMessage(STOP_REPLY))
    return {
        "messages": messages, "answer": STOP_REPLY, "suggested_actions": [{"type": "transfer_human"}],
        "trace": [*state["trace"], {"node": "stop_reply", "outcome": reason}],
    }
