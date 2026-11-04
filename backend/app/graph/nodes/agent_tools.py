"""执行查询或提供工单表单入口，将结果交回 Agent，统一引用并记录弱证据问题。"""

import json
import logging

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.citations import prepare_citations
from app.db import low_confidence_repository
from app.graph.state import ConversationState
from app.tools import engine
from app.tools.engine import ToolRun
from app.tools.registry import get_tool_spec


logger = logging.getLogger(__name__)


async def agent_tools(state: ConversationState) -> dict:
    message = state["messages"][-1]
    if not isinstance(message, AIMessage) or not message.tool_calls:
        raise ValueError("请先准备模型工具申请。")
    calls = message.tool_calls
    ids = [call["id"] for call in calls]
    if any(not call_id for call_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("工具调用 ID 不能为空或重复。")

    allowed = []
    by_id = {}
    result = state["retrieval_result"]
    has_evidence = bool(state["citations"] or (result is not None and result.status == "matched" and result.hits))
    ticket_allowed = (
        state["intent"] in ("退款退货", "售后") and state["order_data"]
        and has_evidence
    )
    for call in calls:
        spec = get_tool_spec(call["name"])
        if (spec is not None and spec.permission == "read"
                and (call["name"] != "create_ticket" or ticket_allowed)):
            allowed.append(call)
            continue
        code = "unknown_tool" if spec is None else "tool_not_allowed"
        reason = ("订单或政策证据不足，暂不提供工单入口。" if call["name"] == "create_ticket"
                  else "该工具不在允许的调用范围内。")
        tool_message = ToolMessage(
            content=json.dumps({"ok": False, "error": {"code": code, "message": reason}}, ensure_ascii=False),
            name=call["name"], tool_call_id=call["id"], status="error",
        )
        by_id[call["id"]] = ToolRun(call["id"], call["name"], False, tool_message, "error")

    for run in await engine.execute_tool_calls(allowed):
        by_id[run.tool_call_id] = run
    # 按申请顺序回填，包含被拒绝的申请；引用编号沿用之前各轮的快照。
    runs, citations = prepare_citations([by_id[call_id] for call_id in ids], existing=state["citations"])
    actions = list(state["suggested_actions"])
    for run in runs:
        if run.name == "transfer_human" and run.ok:
            if not any(action["type"] == "transfer_human" for action in actions):
                actions.append({"type": "transfer_human"})
        if run.name == "create_ticket" and run.ok:
            # 订单和诉求直接取本轮状态，模型只决定是否提供入口。
            actions = [action for action in actions if action["type"] != "create_ticket"]
            actions.append({"type": "create_ticket", "draft": {
                "ticket_type": "退款" if state["intent"] == "退款退货" else "售后",
                "order_id": state["order_data"]["order_id"],
                "description": state["resolved_query"],
            }})
        diagnostic = (run.tool_message.artifact or {}).get("low_confidence")
        if run.name != "query_faq" or not run.ok or not diagnostic:
            continue
        # 消息末尾现在是工具申请，必须回找本轮最后一条用户原话。
        raw_question = next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
        try:
            await low_confidence_repository.add_question(
                conversation_id=state["conversation_id"], raw_question=raw_question,
                reason=diagnostic["reason"], top_score=diagnostic["top_score"],
                threshold=diagnostic["threshold"], retrieved_chunks=diagnostic["retrieved_chunks"],
            )
        except Exception as exc:
            logger.warning(
                "低置信度问题写入失败 conversation_id=%s error_type=%s",
                state["conversation_id"], type(exc).__name__,
            )
    return {
        "messages": [run.tool_message for run in runs],
        "citations": citations,
        "suggested_actions": actions,
        "trace": [*state["trace"], {
            "node": "agent_tools", "outcome": ",".join(f"{run.name}:{run.status}" for run in runs),
        }],
    }
