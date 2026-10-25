"""知识库的 PostgreSQL 读写。"""

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeChunk
from app.db.session import get_session
from app.knowledge_base.documents import Chunk, chunk_fingerprint


async def list_all_questions(session: AsyncSession) -> list[str]:
    """读取正式知识的问题用于抽取查重，不加载答案或计算指纹。"""
    return list(await session.scalars(select(KnowledgeChunk.questions)))


async def list_knowledge_files() -> list[dict]:
    """按来源名称和类型汇总已入库文件，字符数为正文字符总数。"""
    async with get_session() as session:
        result = await session.execute(
            select(
                KnowledgeChunk.source_file,
                func.min(KnowledgeChunk.content_type).label("content_type"),
                func.sum(func.char_length(KnowledgeChunk.answer)).label("chars"),
                func.count(KnowledgeChunk.id).label("chunks"),
            )
            .where(KnowledgeChunk.source_file.is_not(None), KnowledgeChunk.source_file != "")
            .group_by(KnowledgeChunk.source_file)
            .order_by(KnowledgeChunk.source_file)
        )
        return [dict(row) for row in result.mappings()]


async def list_file_chunks(source_file: str) -> list[KnowledgeChunk]:
    """按来源名称精确查询文件的全部知识块，保持入库顺序。"""
    async with get_session() as session:
        result = await session.scalars(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.source_file == source_file)
            .order_by(KnowledgeChunk.id)
        )
        return list(result)


async def list_file_chunk_ids(source_file: str) -> list[int]:
    """只读取指定文件的块 ID，供批量删除向量使用。"""
    async with get_session() as session:
        result = await session.scalars(
            select(KnowledgeChunk.id)
            .where(KnowledgeChunk.source_file == source_file)
            .order_by(KnowledgeChunk.id)
        )
        return list(result)


async def get_vectorized_chunks_by_ids(chunk_ids: list[int]) -> dict[int, KnowledgeChunk]:
    """按 Milvus 命中的 ID 查当前原文，排除已删除和未完成向量化的块。"""
    if not chunk_ids:
        return {}
    async with get_session() as session:
        result = await session.scalars(
            select(KnowledgeChunk).where(
                KnowledgeChunk.id.in_(chunk_ids),
                KnowledgeChunk.vectorize_status == "done",
            )
        )
        return {row.id: row for row in result}


async def list_vectorized_chunk_ids() -> set[int]:
    """只取已完成块的 ID，供向量库核对使用。"""
    async with get_session() as session:
        ids = await session.scalars(
            select(KnowledgeChunk.id).where(KnowledgeChunk.vectorize_status == "done")
        )
        return set(ids)


async def count_vectorized_chunks_by_ids(chunk_ids: list[int]) -> int:
    """查询指定新增块中已回填 done 的数量，用于失败后的进度反馈。"""
    if not chunk_ids:
        return 0
    async with get_session() as session:
        return await session.scalar(select(func.count(KnowledgeChunk.id)).where(
            KnowledgeChunk.id.in_(chunk_ids), KnowledgeChunk.vectorize_status == "done",
        )) or 0


async def delete_file_chunks(source_file: str) -> int:
    """在一个 PostgreSQL 事务中删除指定文件的所有知识块。"""
    async with get_session() as session:
        result = await session.execute(
            delete(KnowledgeChunk).where(KnowledgeChunk.source_file == source_file)
        )
        return result.rowcount


async def get_knowledge_chunk(chunk_id: int, source_file: str) -> KnowledgeChunk | None:
    """按文件名和 ID 找到待删除块，避免误删其他文件中的记录。"""
    async with get_session() as session:
        return await session.scalar(
            select(KnowledgeChunk).where(
                KnowledgeChunk.id == chunk_id,
                KnowledgeChunk.source_file == source_file,
            )
        )


async def delete_knowledge_chunk(chunk_id: int, source_file: str) -> bool:
    """在一个事务中接好相邻块并删除目标；不存在时返回 False。"""
    async with get_session() as session:
        row = await session.scalar(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.id == chunk_id, KnowledgeChunk.source_file == source_file)
            .with_for_update()
        )
        if row is None:
            return False

        previous = await session.get(KnowledgeChunk, row.prev_chunk_id, with_for_update=True) if row.prev_chunk_id else None
        following = await session.get(KnowledgeChunk, row.next_chunk_id, with_for_update=True) if row.next_chunk_id else None
        if previous and (previous.source_file != source_file or previous.next_chunk_id != row.id):
            raise ValueError("知识块的前后关联不一致。")
        if following and (following.source_file != source_file or following.prev_chunk_id != row.id):
            raise ValueError("知识块的前后关联不一致。")
        if previous:
            previous.next_chunk_id = row.next_chunk_id
        if following:
            following.prev_chunk_id = row.prev_chunk_id
        await session.delete(row)
        return True


async def knowledge_status() -> dict[str, int]:
    """一次查询统计已入库知识块及其向量化状态，不读取正文。"""
    async with get_session() as session:
        result = await session.execute(select(
            func.count(KnowledgeChunk.id),
            func.count(KnowledgeChunk.id).filter(KnowledgeChunk.vectorize_status == "pending"),
            func.count(KnowledgeChunk.id).filter(KnowledgeChunk.vectorize_status == "done"),
        ))
        total, pending, done = result.one()
        return {"total": total, "pending": pending, "done": done}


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
            fingerprint=chunk_fingerprint(chunk.category, chunk.questions, chunk.answer),
            category=chunk.category,
            source_file=chunk.source_file,
            questions=chunk.questions,
            answer=chunk.answer,
            section_path=chunk.section_path,
            content_type=chunk.content_type,
            is_key_clause=chunk.is_key_clause,
        )
        session.add(row)
        await session.flush()
        return row.id


async def lock_source_file(session: AsyncSession, source_file: str) -> None:
    """取得文件级事务锁；事务结束时 PostgreSQL 自动释放。"""
    await session.execute(select(func.pg_advisory_xact_lock(func.hashtext(source_file))))


async def get_existing_fingerprints(
    session: AsyncSession, source_file: str, fingerprints: list[str],
) -> set[str]:
    """只查询当前文件中与输入匹配的指纹，不读取正文。"""
    return set(await session.scalars(select(KnowledgeChunk.fingerprint).where(
        KnowledgeChunk.source_file == source_file,
        KnowledgeChunk.fingerprint.in_(fingerprints),
    )))


async def insert_chunks(session: AsyncSession, rows: list[KnowledgeChunk]) -> list[KnowledgeChunk]:
    """保存传入的记录并取得 ID，不查重、不关联、不提交事务。"""
    session.add_all(rows)
    # flush 执行 INSERT 并回填主键；提交和回滚由调用方的事务负责。
    await session.flush()
    return rows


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


async def list_pending_chunks_by_ids(chunk_ids: list[int]) -> list[KnowledgeChunk]:
    """只读取本次上传且仍待向量化的知识块。"""
    if not chunk_ids:
        return []
    async with get_session() as session:
        result = await session.scalars(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_(chunk_ids), KnowledgeChunk.vectorize_status == "pending")
            .order_by(KnowledgeChunk.id)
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
