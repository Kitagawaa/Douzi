from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.db import knowledge_repository, session as database
from app.db.models import KnowledgeChunk
from app.knowledge_base.documents import Chunk


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
async def database_session(anyio_backend, monkeypatch):
    # 独立 schema 中验证真正的 PostgreSQL 写入，测试结束整体回滚。
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            schema = f"test_knowledge_{uuid4().hex}"
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            await connection.run_sync(lambda sync_connection: KnowledgeChunk.__table__.create(sync_connection))
            monkeypatch.setattr(database, "async_session", async_sessionmaker(
                bind=connection, expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            ))
            try:
                yield
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_insert_knowledge_chunk_persists_fields_as_pending():
    chunk = Chunk(
        category="退货退款政策 / 无理由退货",
        questions="适用范围",
        answer="签收后七天内可申请。",
        section_path="退货退款政策 / 无理由退货 / 适用范围",
        content_type="policy",
        is_key_clause=True,
    )

    chunk_id = await knowledge_repository.insert_knowledge_chunk(chunk)

    async with database.get_session() as session:
        saved = await session.get(KnowledgeChunk, chunk_id)
        assert saved is not None
        assert saved.category == chunk.category
        assert saved.questions == chunk.questions
        assert saved.answer == chunk.answer
        assert saved.section_path == chunk.section_path
        assert saved.content_type == chunk.content_type
        assert saved.is_key_clause is True
        assert saved.vectorize_status == "pending"
        assert saved.vector_id is None

    assert await knowledge_repository.count_chunks_by_content_types({"policy"}) == 1
    assert await knowledge_repository.count_chunks_by_content_types({"faq"}) == 0


@pytest.mark.anyio
async def test_set_chunk_neighbors_updates_existing_row():
    chunk = Chunk("售后政策", "退款", "可以退款。", "售后政策 / 退款", "policy")
    first_id = await knowledge_repository.insert_knowledge_chunk(chunk)
    second_id = await knowledge_repository.insert_knowledge_chunk(chunk)

    await knowledge_repository.set_chunk_neighbors(first_id, None, second_id)
    await knowledge_repository.set_chunk_neighbors(second_id, first_id, None)

    async with database.get_session() as session:
        first = await session.get(KnowledgeChunk, first_id)
        second = await session.get(KnowledgeChunk, second_id)
        assert (first.prev_chunk_id, first.next_chunk_id) == (None, second_id)
        assert (second.prev_chunk_id, second.next_chunk_id) == (first_id, None)


@pytest.mark.anyio
async def test_pending_chunks_are_ordered_and_marked_one_at_a_time():
    chunk = Chunk("售后政策", "退款", "可以退款。", "售后政策 / 退款", "policy")
    ids = [await knowledge_repository.insert_knowledge_chunk(chunk) for _ in range(3)]

    assert [row.id for row in await knowledge_repository.list_pending_chunks(limit=2)] == ids[:2]
    assert await knowledge_repository.count_pending_chunks() == 3

    await knowledge_repository.mark_chunk_vectorized(ids[0])

    assert [row.id for row in await knowledge_repository.list_pending_chunks(limit=2)] == ids[1:]
    assert await knowledge_repository.count_pending_chunks() == 2
    async with database.get_session() as session:
        first = await session.get(KnowledgeChunk, ids[0])
        second = await session.get(KnowledgeChunk, ids[1])
        assert (first.vector_id, first.vectorize_status) == (str(ids[0]), "done")
        assert (second.vector_id, second.vectorize_status) == (None, "pending")
