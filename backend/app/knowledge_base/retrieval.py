"""从 Milvus 召回知识块，并以 PostgreSQL 中的当前原文为准。"""

import asyncio

from app.config import settings
from app.core import embeddings
from app.db import knowledge_repository
from app.knowledge_base import milvus_client


def _search_hits(vector: list[float], top_k: int) -> list[dict]:
    """同步 Milvus 客户端只在工作线程内创建、使用和关闭。"""
    client = milvus_client.get_client()
    try:
        if not client.has_collection(milvus_client.COLLECTION, timeout=milvus_client.TIMEOUT):
            return []
        return milvus_client.search(client, vector, top_k)
    finally:
        client.close()


async def search_knowledge(question: str, top_k: int, *, min_score: float | None = None) -> list[dict]:
    """先过滤低相似度，再按排名读取原文；min_score 供离线评估覆盖配置。"""
    vector = await embeddings.embed_query(question.strip())
    hits = await asyncio.to_thread(_search_hits, vector, top_k)
    threshold = settings.retrieval_min_score if min_score is None else min_score
    hits = [hit for hit in hits if hit["score"] >= threshold]
    if not hits:
        return []

    saved = await knowledge_repository.get_vectorized_chunks_by_ids([hit["id"] for hit in hits])
    return [
        {
            "id": hit["id"],
            "source_file": saved[hit["id"]].source_file,
            "score": hit["score"],
            "category": saved[hit["id"]].category,
            "section_path": saved[hit["id"]].section_path or "",
            "questions": saved[hit["id"]].questions,
            "answer": saved[hit["id"]].answer,
        }
        for hit in hits if hit["id"] in saved
    ]
