"""将 PostgreSQL 中待处理的知识块分批向量化并写入 Milvus。"""

import asyncio

from app.core import embeddings
from app.db import knowledge_repository
from app.knowledge_base import milvus_client


def _upsert_batch(rows: list[dict]) -> None:
    """同步 Milvus SDK 操作在同一个工作线程内创建并关闭客户端。"""
    client = milvus_client.get_client()
    try:
        milvus_client.ensure_collection(client)
        milvus_client.upsert_vectors(client, rows)
    finally:
        client.close()


async def _vectorize_batch(chunks: list) -> int:
    # 每个知识块独立生成一段文本；先检查整批长度，再调用付费 Embedding 服务。
    # Milvus 写入时也调用同一拼接方法生成 text，保证 dense 与 BM25 内容一致。
    texts = [milvus_client.build_search_text(chunk.category, chunk.questions, chunk.answer)
             for chunk in chunks]
    vectors = await embeddings.embed_texts(texts)
    # 保留原文字段；_upsert_batch 内补充 text，sparse 交给 Milvus 的 BM25 函数生成。
    rows = [
        {
            "id": chunk.id,
            "vector": vector,
            "question": chunk.questions,
            "answer": chunk.answer,
            "category": chunk.category,
            "section_path": chunk.section_path or "",
            "content_type": chunk.content_type or "",
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    await asyncio.to_thread(_upsert_batch, rows)
    # 只有 Milvus 写入成功才标记 done；中途失败的 pending 可按相同 ID 覆盖补跑。
    for chunk in chunks:
        await knowledge_repository.mark_chunk_vectorized(chunk.id)
    return len(chunks)


async def vectorize_chunk_ids(chunk_ids: list[int], batch_size: int = 100) -> int:
    """只向量化指定的块；失败时保留已完成块，余下块可走 pending 补跑。"""
    if batch_size < 1:
        raise ValueError("batch_size 必须大于 0。")
    completed = 0
    for start in range(0, len(chunk_ids), batch_size):
        chunks = await knowledge_repository.list_pending_chunks_by_ids(chunk_ids[start:start + batch_size])
        if chunks:
            completed += await _vectorize_batch(chunks)
    return completed


async def vectorize_pending(batch_size: int = 100) -> int:
    """逐批处理 pending；失败立即退出，已回填 done 的块保持完成。"""
    if batch_size < 1:
        raise ValueError("batch_size 必须大于 0。")

    completed = 0
    while True:
        chunks = await knowledge_repository.list_pending_chunks(limit=batch_size)
        if not chunks:
            return completed

        completed += await _vectorize_batch(chunks)
