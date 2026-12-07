"""执行查询或提供工单表单入口，将结果交回 Agent，统一引用并记录弱证据问题。"""

import logging

from langchain_core.messages import AIMessage, HumanMessage

from app.core.citations import prepare_citations
from app.db import low_confidence_repository
from app.graph.state import ConversationState
from app.tools import engine
from app.tools.registry import ToolSpec


logger = logging.getLogger(__name__)


async def agent_tools(state: ConversationState, *, specs: dict[str, ToolSpec]) -> dict:
    message = state["messages"][-1]
    if not isinstance(message, AIMessage) or not message.tool_calls:
        raise ValueError("请先准备模型工具申请。")
    calls = message.tool_calls
    call_ids = [call["id"] for call in calls]
    if any(not call_id for call_id in call_ids) or len(set(call_ids)) != len(call_ids):
        raise ValueError("工具调用 ID 不能为空或重复。")

    denied_calls = {}
    # 工单入口先检查订单和政策依据，其余工具按本轮权限放行。
    result = state["retrieval_result"]
    has_evidence = bool(
        state["citations"]
        or (result is not None and result.status == "matched" and result.hits)
    )
    ticket_allowed = (
        state["intent"] in ("退款退货", "售后") and state["order_data"]
        and has_evidence
    )
    for call in calls:
        spec = specs.get(call["name"])
        if spec is None:
            # 未知工具交给引擎返回错误并记录，不能误标成权限拒绝。
            continue
        if ((spec.permission != "read" and call["name"] != "create_ticket")
                or (call["name"] == "show_ticket_form" and not ticket_allowed)):
            denied_calls[call["id"]] = (
                "订单或政策证据不足，暂不提供工单入口。" if call["name"] == "show_ticket_form"
                else "该工具不在允许的调用范围内。"
            )

    # 全部调用交给引擎，统一执行或拒绝，并保存审计后按原顺序返回。
    runs = await engine.execute_tool_calls(
        calls, specs=specs, conversation_id=state["conversation_id"], denied_calls=denied_calls,
        ticket_requested=state.get("ticket_requested", False),
    )
    runs, citations = prepare_citations(runs, existing=state["citations"])
    # 将工具结果转换为前端入口，并记录 FAQ 的弱证据问题。
    actions = list(state["suggested_actions"])
    for run in runs:
        if run.name == "transfer_human" and run.ok:
            if not any(action["type"] == "transfer_human" for action in actions):
                actions.append({"type": "transfer_human"})
        if run.name == "show_ticket_form" and run.ok:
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
        **({"ticket_requested": False} if any(
            run.name == "create_ticket" and run.error_code != "invalid_arguments" for run in runs
        ) else {}),
        "messages": [run.tool_message for run in runs],
        "citations": citations,
        "suggested_actions": actions,
        "trace": [*state["trace"], {
            "node": "agent_tools", "outcome": ",".join(f"{run.name}:{run.status}" for run in runs),
        }],
    }
