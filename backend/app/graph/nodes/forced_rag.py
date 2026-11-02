"""知识类强制检索节点，复用混合检索器，保存证据与诊断，不生成答案。"""

from app.core.citations import number_knowledge_hits
from app.graph.routing import route_by_intent
from app.graph.state import ConversationState
from app.knowledge_base import retrieval


async def forced_rag(state: ConversationState) -> dict:
    if route_by_intent(state) != "knowledge":
        raise ValueError("强制检索只接受知识类意图。")
    question = state["resolved_query"]
    if not question.strip():
        raise ValueError("请先准备本轮问题。")

    # 直接调用检索服务，异常继续传播，不能当作证据不足。
    result = await retrieval.search_knowledge_result(question)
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
        "route": "knowledge",
        "retrieval_result": result,
        "citations": citations,
        "trace": [*state["trace"], {"node": "forced_rag", "outcome": result.status}],
    }
