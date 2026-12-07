from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.db import knowledge_repository, session as database
from app.db.models import KnowledgeChunk
from app.knowledge_base.documents import Chunk, chunk_fingerprint
from app.knowledge_base import ingestion


async def import_rows(source_file, rows):
    """以 Markdown 调用真正的业务入口，验证查重和关联行为。"""
    markdown = "\n\n".join(f"# {row.category}\n\n## {row.questions}\n\n{row.answer}" for row in rows)
    return await ingestion.import_markdown(source_file, markdown, rows[0].content_type)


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
        source_file="退货退款政策",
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
        assert saved.source_file == "退货退款政策"
        assert saved.vectorize_status == "pending"
        assert saved.vector_id is None

    assert await knowledge_repository.count_chunks_by_content_types({"policy"}) == 1
    assert await knowledge_repository.count_chunks_by_content_types({"faq"}) == 0


@pytest.mark.anyio
async def test_vectorized_ids_excludes_pending_chunks():
    chunk = Chunk("配送", "运费", "满99包邮", "配送 / 运费", "policy")
    done_id = await knowledge_repository.insert_knowledge_chunk(chunk)
    await knowledge_repository.insert_knowledge_chunk(chunk)
    await knowledge_repository.mark_chunk_vectorized(done_id)
    assert await knowledge_repository.list_vectorized_chunk_ids() == {done_id}
    counter = getattr(knowledge_repository, "count_vectorized_chunks_by_ids", None)
    assert counter is not None
    assert await counter([done_id]) == 1
    assert await counter([]) == 0
    assert await counter([done_id + 1]) == 0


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


@pytest.mark.anyio
async def test_knowledge_status_counts_saved_chunks_by_state():
    assert await knowledge_repository.knowledge_status() == {"total": 0, "pending": 0, "done": 0}
    chunk = Chunk("售后政策", "退款", "可以退款。", "售后政策 / 退款", "policy")
    ids = [await knowledge_repository.insert_knowledge_chunk(chunk) for _ in range(3)]
    await knowledge_repository.mark_chunk_vectorized(ids[0])
    assert await knowledge_repository.knowledge_status() == {"total": 3, "pending": 2, "done": 1}


@pytest.mark.anyio
async def test_source_file_accepts_shared_filename_and_missing_source():
    async with database.get_session() as session:
        rows = [KnowledgeChunk(
            category="售后", questions="退款", answer=f"联系客服 {index}。", source_file=source,
            fingerprint=chunk_fingerprint("售后", "退款", f"联系客服 {index}。"),
        ) for index, source in enumerate(("returns-policy.md", "returns-policy.md", None))]
        session.add_all(rows)
        await session.flush()
        ids = [row.id for row in rows]
    async with database.get_session() as session:
        saved = [await session.get(KnowledgeChunk, row_id) for row_id in ids]
        assert [row.source_file for row in saved] == ["returns-policy.md", "returns-policy.md", None]


@pytest.mark.anyio
async def test_insert_file_chunks_links_rows_and_skips_duplicates():
    rows = [
        Chunk("运费", "包邮", "满 99 元包邮。", "运费 / 包邮", "policy", source_file="运费.md"),
        Chunk("运费", "偏远地区", "运费另计。", "运费 / 偏远地区", "policy", source_file="运费.md"),
    ]
    result = await import_rows("运费.md", rows)
    ids = result["chunk_ids"]
    assert result["skipped"] == 0
    saved = await knowledge_repository.list_file_chunks("运费.md")
    assert [row.id for row in saved] == ids
    assert [(row.prev_chunk_id, row.next_chunk_id) for row in saved] == [(None, ids[1]), (ids[0], None)]
    assert [row.vectorize_status for row in saved] == ["pending", "pending"]
    assert await import_rows("运费.md", rows) == {"chunk_ids": [], "skipped": 2}
    assert await knowledge_repository.list_file_chunk_ids("运费.md") == ids


@pytest.mark.anyio
async def test_incremental_upload_preserves_old_blocks_and_breaks_at_duplicates():
    def chunks(names):
        return [Chunk("分类", name, name, f"分类 / {name}", "policy") for name in names]
    async def insert(filename, names):
        rows = chunks(names)
        return await import_rows(filename, rows)
    old = await insert("材料.md", "ABC")
    await knowledge_repository.mark_chunk_vectorized(old["chunk_ids"][0])
    result = await insert("材料.md", "ADECFD")
    assert result["skipped"] == 3
    saved = await knowledge_repository.list_file_chunks("材料.md")
    assert [row.questions for row in saved] == list("ABCDEF")
    a, b, c, d, e, f = saved
    assert a.vectorize_status == "done"
    assert (a.next_chunk_id, b.prev_chunk_id, b.next_chunk_id, c.prev_chunk_id) == (b.id, a.id, c.id, b.id)
    assert (d.prev_chunk_id, d.next_chunk_id, e.prev_chunk_id, e.next_chunk_id) == (None, e.id, d.id, None)
    assert (f.prev_chunk_id, f.next_chunk_id) == (None, None)
    assert (await insert("另一个.md", "ABC"))["skipped"] == 0
    changed = Chunk("分类", "B", "B 修改后", "分类 / B", "policy")
    assert (await import_rows("材料.md", [changed]))["skipped"] == 0
    assert len(await knowledge_repository.list_file_chunks("材料.md")) == 7


@pytest.mark.anyio
async def test_failed_file_import_rolls_back_all_new_rows():
    from sqlalchemy.exc import DBAPIError
    rows = [Chunk("分类", "A", "A", "分类 / A", "policy"),
            Chunk("x" * 256, "B", "B", "分类 / B", "policy")]
    with pytest.raises(DBAPIError):
        await import_rows("失败.md", rows)
    assert await knowledge_repository.list_file_chunks("失败.md") == []


@pytest.mark.anyio
async def test_repository_insert_only_persists_rows_in_callers_transaction():
    insert_chunks = getattr(knowledge_repository, "insert_chunks", None)
    assert insert_chunks is not None
    row = KnowledgeChunk(category="分类", questions="A", answer="A", source_file="事务.md",
                         fingerprint=chunk_fingerprint("分类", "A", "A"))
    with pytest.raises(RuntimeError, match="rollback"):
        async with database.get_session() as session:
            saved = await insert_chunks(session, [row])
            assert saved == [row]
            assert row.id is not None
            raise RuntimeError("rollback")
    assert await knowledge_repository.list_file_chunks("事务.md") == []


@pytest.mark.anyio
async def test_concurrent_file_import_uses_separate_database_sessions(monkeypatch):
    import asyncio
    schema = f"test_concurrent_{uuid4().hex}"
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(settings.database_url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.run_sync(lambda sync: KnowledgeChunk.__table__.create(sync))
        monkeypatch.setattr(database, "async_session", async_sessionmaker(engine, expire_on_commit=False))
        rows = [Chunk("分类", "A", "A", "分类 / A", "policy")]
        results = await asyncio.wait_for(asyncio.gather(*[
            import_rows("并发.md", rows) for _ in range(2)
        ]), timeout=10)
        assert sorted(len(result["chunk_ids"]) for result in results) == [0, 1]
        assert sorted(result["skipped"] for result in results) == [0, 1]
        assert len(await knowledge_repository.list_file_chunks("并发.md")) == 1
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


@pytest.mark.anyio
async def test_files_aggregate_saved_characters_and_chunks_match_exact_source():
    assert await knowledge_repository.list_knowledge_files() == []
    chunks = [
        Chunk("相同分类", "退款", "可以退款。", "售后 / 退款", "policy", source_file="售后政策"),
        Chunk("另一个分类", "运费", "买家承担。", "售后 / 运费", "policy", source_file="售后政策"),
        Chunk("相同分类", "开票", "请申请。", "开票 / 申请", "faq", source_file="开票说明"),
        Chunk("相同分类", "未知", "没有来源。", "", "faq"),
    ]
    ids = [await knowledge_repository.insert_knowledge_chunk(chunk) for chunk in chunks]
    assert await knowledge_repository.list_knowledge_files() == [
        {"source_file": "售后政策", "content_type": "policy", "chars": 10, "chunks": 2},
        {"source_file": "开票说明", "content_type": "faq", "chars": 4, "chunks": 1},
    ]
    saved = await knowledge_repository.list_file_chunks("售后政策")
    assert [row.id for row in saved] == ids[:2]
    assert [row.answer for row in saved] == ["可以退款。", "买家承担。"]
    assert await knowledge_repository.list_file_chunks("售后") == []


@pytest.mark.anyio
async def test_delete_file_removes_only_its_chunks():
    rows = [
        Chunk("同分类", "一", "正文", "同分类 / 一", "policy", source_file="售后政策"),
        Chunk("同分类", "二", "正文", "同分类 / 二", "policy", source_file="售后政策"),
        Chunk("同分类", "三", "正文", "同分类 / 三", "policy", source_file="其他文件"),
    ]
    ids = [await knowledge_repository.insert_knowledge_chunk(row) for row in rows]
    await knowledge_repository.set_chunk_neighbors(ids[0], None, ids[1])
    await knowledge_repository.set_chunk_neighbors(ids[1], ids[0], None)
    assert await knowledge_repository.list_file_chunk_ids("售后政策") == ids[:2]
    assert await knowledge_repository.list_file_chunk_ids("不存在") == []

    assert await knowledge_repository.delete_file_chunks("售后政策") == 2
    assert await knowledge_repository.list_file_chunk_ids("售后政策") == []
    assert await knowledge_repository.list_file_chunk_ids("其他文件") == ids[2:]
    assert await knowledge_repository.delete_file_chunks("售后政策") == 0


@pytest.mark.anyio
async def test_delete_middle_chunk_repairs_neighbors_in_one_transaction():
    chunk = Chunk("售后", "退款", "正文", "售后 / 退款", "policy", source_file="售后政策")
    ids = []
    for index in range(3):
        chunk.answer = f"正文 {index}"
        ids.append(await knowledge_repository.insert_knowledge_chunk(chunk))
    await knowledge_repository.set_chunk_neighbors(ids[0], None, ids[1])
    await knowledge_repository.set_chunk_neighbors(ids[1], ids[0], ids[2])
    await knowledge_repository.set_chunk_neighbors(ids[2], ids[1], None)
    assert await knowledge_repository.delete_knowledge_chunk(ids[1], "售后政策") is True
    async with database.get_session() as session:
        first, middle, last = [await session.get(KnowledgeChunk, row_id) for row_id in ids]
        assert middle is None
        assert (first.prev_chunk_id, first.next_chunk_id) == (None, ids[2])
        assert (last.prev_chunk_id, last.next_chunk_id) == (ids[0], None)
    assert await knowledge_repository.delete_knowledge_chunk(ids[1], "售后政策") is False


@pytest.mark.anyio
async def test_delete_chunk_respects_source_and_edge_links():
    chunk = Chunk("售后", "退款", "正文", "售后 / 退款", "policy", source_file="售后政策")
    first_id = await knowledge_repository.insert_knowledge_chunk(chunk)
    chunk.answer = "另一段正文"
    last_id = await knowledge_repository.insert_knowledge_chunk(chunk)
    await knowledge_repository.set_chunk_neighbors(first_id, None, last_id)
    await knowledge_repository.set_chunk_neighbors(last_id, first_id, None)
    assert await knowledge_repository.delete_knowledge_chunk(first_id, "其他文件") is False
    assert await knowledge_repository.delete_knowledge_chunk(first_id, "售后政策") is True
    async with database.get_session() as session:
        last = await session.get(KnowledgeChunk, last_id)
        assert (last.prev_chunk_id, last.next_chunk_id) == (None, None)
    assert await knowledge_repository.delete_knowledge_chunk(last_id, "售后政策") is True
    assert await knowledge_repository.list_file_chunks("售后政策") == []
