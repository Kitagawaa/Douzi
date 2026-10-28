"""默认混合召回与精排，另提供三个单独运行的评测对照模式。"""

import asyncio
from typing import Literal

from app.config import settings
from app.core import embeddings, reranker
from app.db import knowledge_repository
from app.knowledge_base import milvus_client


def _search_hits(vector: list[float] | None, question: str, top_k: int,
                 strategy: str = "hybrid", *, bm25_text: str | None = None) -> list[dict]:
    """在线程内执行召回，并保证异常时也关闭同步客户端。"""
    bm25_query = question if bm25_text is None else bm25_text
    client = milvus_client.get_client()
    try:
        if not client.has_collection(milvus_client.COLLECTION, timeout=milvus_client.TIMEOUT):
            return []
        if strategy in ("vector", "bm25"):
            return milvus_client.search_single(
                client, bm25_query if strategy == "bm25" else vector, top_k,
                field="sparse" if strategy == "bm25" else "vector",
            )
        return milvus_client.search_hybrid(
            client, vector, bm25_query, top_k,
            recall_k=settings.retrieval_recall_k, rrf_k=settings.retrieval_rrf_k,
        )
    finally:
        client.close()


async def _recall_candidates(question: str, top_k: int | None = None,
                             strategy: str = "hybrid", *, bm25_text: str | None = None) -> list[dict]:
    """按召回排名回查 PostgreSQL，排除失效知识。"""
    if bm25_text is not None:
        bm25_text = bm25_text.strip()
        if strategy != "vector" and not bm25_text:
            raise ValueError("bm25_text 不能为空白。")
    vector = await embeddings.embed_query(question) if strategy != "bm25" else None
    limit = settings.retrieval_fusion_k if top_k is None else top_k
    # 扩展文本只给关键词路，question 仍用于向量化和后续精排。
    hits = await asyncio.to_thread(
        _search_hits, vector, question, limit, strategy, bm25_text=bm25_text,
    )
    if not hits:
        return []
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


async def search_knowledge(
    question: str, top_k: int | None = None, *,
    strategy: Literal["vector", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
    bm25_text: str | None = None,
) -> list[dict]:
    """默认执行完整链路；对照模式只召回，top_k 均表示最终返回上限。"""
    if strategy not in ("vector", "bm25", "hybrid", "hybrid_rerank"):
        raise ValueError("未知检索策略。")
    limit = settings.retrieval_rerank_top_k if top_k is None else top_k
    if type(limit) is not int or not 1 <= limit <= settings.retrieval_fusion_k:
        raise ValueError("精排返回数必须为正整数，且不超过融合候选数。")
    question = question.strip()
    if not question:
        return []
    # 三个对照模式只返回原始排名，不应用精排门槛；默认仍为完整在线链路。
    if strategy != "hybrid_rerank":
        return await _recall_candidates(question, limit, strategy, bm25_text=bm25_text)
    candidates = await _recall_candidates(question, bm25_text=bm25_text)
    if not candidates:
        return []
    ranked = await _rerank_candidates(question, candidates, limit)
    # 最高分判断整批证据是否可用，不按 COSINE 或 RRF 分数过滤。
    if ranked[0]["score"] < settings.retrieval_rerank_min_score:
        return []
    return ranked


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
