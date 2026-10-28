"""默认混合召回与精排，另提供三个单独运行的评测对照模式。"""

from dataclasses import dataclass
from typing import Literal

from app.core import embeddings, reranker
from app.db import knowledge_repository
from app.knowledge_base import milvus_client


# 检索参数统一在此调整，在线调用与评测脚本共用。
RECALL_K = 50  # 向量、BM25 每路最多召回的数量。
FUSION_K = 50  # 融合候选数，同时作为最终返回数量的上限。
RRF_K = 60  # RRF 排名融合的平滑参数。
RERANK_MIN_SCORE = 0.3  # 最高精排分低于此值时，整批证据不交给模型。


@dataclass
class RetrievalResult:
    """区分证据不足与正常命中，并保留门槛过滤前的精排结果。"""

    hits: list[dict]
    status: Literal["matched", "no_hit", "low_score"]
    top_score: float | None
    threshold: float
    retrieved_chunks: list[dict]


async def search_knowledge(
    question: str, top_k: int = 10, *,
    strategy: Literal["vector", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
    bm25_text: str | None = None,
) -> list[dict]:
    """默认执行完整链路；对照模式只召回，top_k 均表示最终返回上限。"""
    if strategy not in ("vector", "bm25", "hybrid", "hybrid_rerank"):
        raise ValueError("未知检索策略。")
    if type(top_k) is not int or not 1 <= top_k <= FUSION_K:
        raise ValueError(f"top_k 必须为 1 到 {FUSION_K} 的整数。")
    question = question.strip()
    if not question:
        return []
    # 三个对照模式只返回原始排名，不应用精排门槛；默认仍为完整在线链路。
    if strategy != "hybrid_rerank":
        return await _recall_candidates(question, top_k, strategy, bm25_text=bm25_text)
    result = await search_knowledge_result(question, top_k, bm25_text=bm25_text)
    return result.hits


async def search_knowledge_result(
    question: str, top_k: int = 10, *, bm25_text: str | None = None,
) -> RetrievalResult:
    """在线混合检索：正常返回判断依据，服务异常继续抛出。"""
    if type(top_k) is not int or not 1 <= top_k <= FUSION_K:
        raise ValueError(f"top_k 必须为 1 到 {FUSION_K} 的整数。")
    question = question.strip()
    if not question:
        raise ValueError("检索问题不能为空白。")
    # 同一次检索使用同一个门槛，保证判断与后续记录一致。
    threshold = RERANK_MIN_SCORE
    candidates = await _recall_candidates(question, bm25_text=bm25_text)
    if not candidates:
        return RetrievalResult([], "no_hit", None, threshold, [])
    ranked = await _rerank_candidates(question, candidates, top_k)
    # 最高分判断整批证据是否可用，不按 COSINE 或 RRF 分数过滤。
    top_score = ranked[0]["score"]
    if top_score < threshold:
        return RetrievalResult([], "low_score", top_score, threshold, ranked)
    return RetrievalResult(ranked, "matched", top_score, threshold, ranked)


async def _recall_candidates(question: str, top_k: int | None = None,
                             strategy: str = "hybrid", *, bm25_text: str | None = None) -> list[dict]:
    """将问题向量化并查询 Milvus，再按召回排名从 PostgreSQL 获取正文，排除失效知识。"""
    if bm25_text is not None:
        bm25_text = bm25_text.strip()
        if strategy != "vector" and not bm25_text:
            raise ValueError("bm25_text 不能为空白。")
    # 将输入向量化
    vector = await embeddings.embed_query(question) if strategy != "bm25" else None
    limit = FUSION_K if top_k is None else top_k
    # bm25_text 扩展文本只给关键词搜索，question 仍用于向量化和后续精排。
    hits = await _search_hits(
        vector, question, limit, strategy, bm25_text=bm25_text,
    )
    if not hits: return []

    # 根据 milvus 查询返回，回查 pgsql 正文原文
    saved = await knowledge_repository.get_vectorized_chunks_by_ids([hit["id"] for hit in hits])
    return [
        {"id": hit["id"], "score": hit["score"],
         "score_type": {"vector": "COSINE", "bm25": "BM25", "hybrid": "RRF"}[strategy],
         "source_file": saved[hit["id"]].source_file,
         "category": saved[hit["id"]].category,
         "section_path": saved[hit["id"]].section_path or "",
         "questions": saved[hit["id"]].questions,
         "answer": saved[hit["id"]].answer}
        for hit in hits if hit["id"] in saved
    ]


async def _search_hits(vector: list[float] | None, question: str, top_k: int,
                 strategy: str = "hybrid", *, bm25_text: str | None = None) -> list[dict]:
    """异步执行召回，正常、异常及取消时均释放当前客户端。"""
    bm25_query = question if bm25_text is None else bm25_text
    client = milvus_client.get_async_client()
    try:
        if not await client.has_collection(milvus_client.COLLECTION, timeout=milvus_client.TIMEOUT):
            raise RuntimeError("知识库集合不存在，无法执行检索。")
        if strategy in ("vector", "bm25"):
            return await milvus_client.search_single_async(
                client, bm25_query if strategy == "bm25" else vector, top_k,
                field="sparse" if strategy == "bm25" else "vector",
            )
        return await milvus_client.search_hybrid_async(
            client, vector, bm25_query, top_k,
            recall_k=RECALL_K, rrf_k=RRF_K,
        )
    finally:
        await client.close()


async def _rerank_candidates(question: str, candidates: list[dict], limit: int) -> list[dict]:
    """复用同一候选池做精排，返回原始排名；证据门槛由在线入口判断。"""
    if not candidates:
        return []
    documents = [milvus_client.build_search_text(
        item["category"], item["questions"], item["answer"],
    ) for item in candidates]
    ranked = await reranker.rerank(question, documents, top_n=min(limit, len(candidates)))
    return [
        {**candidates[item["index"]], "rrf_score": candidates[item["index"]]["score"],
         "score": item["relevance_score"], "score_type": "RERANK"}
        for item in ranked
    ]
