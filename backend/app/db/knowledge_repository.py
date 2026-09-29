"""知识库的 PostgreSQL 读写。"""

from sqlalchemy import func, select

from app.db.models import KnowledgeChunk
from app.db.session import get_session
from app.knowledge_base.documents import Chunk


async def count_chunks_by_content_types(content_types: set[str]) -> int:
    """统计指定知识材料类型的已有原文块。"""
    if not content_types:
        return 0
    async with get_session() as session:
        result = await session.scalar(
            select(func.count(KnowledgeChunk.id)).where(
                KnowledgeChunk.content_type.in_(content_types)
            )
        )
        return result or 0


async def insert_knowledge_chunk(chunk: Chunk) -> int:
    """保存一块原文为 pending，返回 PostgreSQL 生成的主键。"""
    async with get_session() as session:
        row = KnowledgeChunk(
            category=chunk.category,
            questions=chunk.questions,
            answer=chunk.answer,
            section_path=chunk.section_path,
            content_type=chunk.content_type,
            is_key_clause=chunk.is_key_clause,
        )
        session.add(row)
        await session.flush()
        return row.id


async def set_chunk_neighbors(chunk_id: int, prev_id: int | None,
                              next_id: int | None) -> None:
    """更新一块原文在同一知识材料中的前后块 ID。"""
    async with get_session() as session:
        row = await session.get(KnowledgeChunk, chunk_id)
        if row is None:
            raise ValueError(f"知识块不存在：{chunk_id}")
        row.prev_chunk_id = prev_id
        row.next_chunk_id = next_id


async def list_pending_chunks(limit: int = 100) -> list[KnowledgeChunk]:
    """按 ID 读取最多 limit 个待向量化的知识块。"""
    if limit < 1:
        raise ValueError("limit 必须大于 0。")
    async with get_session() as session:
        result = await session.scalars(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.vectorize_status == "pending")
            .order_by(KnowledgeChunk.id)
            .limit(limit)
        )
        return list(result)


async def count_pending_chunks() -> int:
    """统计尚未写入 Milvus 的知识块。"""
    async with get_session() as session:
        count = await session.scalar(
            select(func.count(KnowledgeChunk.id))
            .where(KnowledgeChunk.vectorize_status == "pending")
        )
        return count or 0


async def mark_chunk_vectorized(chunk_id: int) -> None:
    """单块回填向量 ID 并标记完成，失败不影响此前已完成的块。"""
    async with get_session() as session:
        row = await session.get(KnowledgeChunk, chunk_id)
        if row is None:
            raise ValueError(f"知识块不存在：{chunk_id}")
        row.vector_id = str(chunk_id)
        row.vectorize_status = "done"
