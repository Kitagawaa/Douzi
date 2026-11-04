"""知识兜底节点，记录证据不足的问题并返回固定回复；记录失败不阻断回复。"""

import logging

from langchain_core.messages import AIMessage

from app.db import low_confidence_repository
from app.graph.state import ConversationState


logger = logging.getLogger(__name__)
FALLBACK_REPLY = "暂时没有查到足够明确的知识依据，无法准确回答这个问题。"


async def fallback_reply(state: ConversationState) -> dict:
    result = state["retrieval_result"]
    if result is None or state["evidence_sufficient"] is not False:
        raise ValueError("请先确认知识证据不足。")

    try:
        await low_confidence_repository.add_question(
            conversation_id=state["conversation_id"],
            # 原话取自本轮用户消息，不使用可能被改写的检索问题。
            raw_question=state["messages"][-1].content,
            reason="无有效召回证据" if result.status == "no_hit" else "最高精排分低于门槛",
            top_score=result.top_score,
            threshold=result.threshold,
            retrieved_chunks=[{
                "chunk_id": item["id"], "source_file": item.get("source_file"),
                "section_path": item.get("section_path") or "",
                "question": item["questions"], "answer": item["answer"], "score": item["score"],
            } for item in result.retrieved_chunks],
        )
    except Exception as exc:
        # 不打印异常正文，避免将 SQL 参数、用户原话或证据写入日志。
        logger.warning(
            "低置信度问题写入失败 conversation_id=%s error_type=%s",
            state["conversation_id"], type(exc).__name__,
        )

    return {
        "route": "knowledge",
        "answer": FALLBACK_REPLY,
        "messages": [AIMessage(FALLBACK_REPLY)],
        "suggested_actions": [{"type": "transfer_human"}],
        "trace": [*state["trace"], {"node": "fallback_reply", "outcome": "reply"}],
    }
