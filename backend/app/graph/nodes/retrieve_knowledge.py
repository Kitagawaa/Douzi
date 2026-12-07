"""按处理路径调用知识检索，统一保存证据和引用。"""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from app.core.citations import number_knowledge_hits
from app.graph.routing import route_by_intent
from app.graph.state import ConversationState
from app.knowledge_base import retrieval


# 用现有标注题校准的普通知识问答精排门槛。
KNOWLEDGE_CHAT_MIN_SCORE = 0.15


async def retrieve_knowledge(state: ConversationState, *, model: BaseChatModel | None = None) -> dict:
    route = route_by_intent(state)
    if route not in ("knowledge", "refund_flow"):
        raise ValueError("当前意图不属于知识检索路径。")
    question = state["resolved_query"]
    if not question.strip():
        raise ValueError("请先准备本轮问题。")

    # 查询生成和检索由检索服务完成，本节点负责读取输入和保存结果。
    if route == "refund_flow":
        if not state["order_data"]:
            raise ValueError("请先选择订单。")
        result = await retrieval.search_knowledge_multi_query(
            question, context=json.dumps(state["order_data"], ensure_ascii=False), model=model,
        )
    else:
        result = await retrieval.search_knowledge_with_expansion(
            question, model=model, threshold=KNOWLEDGE_CHAT_MIN_SCORE,
        )
    # 在模型开始生成文字前准备引用，前端才能及时解析正文里的 [1] 等编号。
    hits = [{
        "chunk_id": item["id"],
        "source_file": item.get("source_file"),
        "section_path": item.get("section_path") or "",
        "question": item["questions"],
        "answer": item["answer"],
    } for item in result.hits] if result.status == "matched" else []
    _, citations = number_knowledge_hits(hits, existing=state["citations"])
    return {
        "route": route,
        "retrieval_result": result,
        "citations": citations,
        "trace": [*state["trace"], {"node": "retrieve_knowledge", "outcome": result.status}],
    }
