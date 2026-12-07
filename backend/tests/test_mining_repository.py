from datetime import UTC, datetime
from importlib import import_module
from uuid import uuid4

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.db import conversation_repository, session as database
from app.db.models import Conversation, Message, QaExtractionStaging


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
async def isolated_database(anyio_backend, monkeypatch):
    # 只在隔离 schema 中测试，整体回滚，不修改真实会话和候选。
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            schema = f"test_mining_{uuid4().hex}"
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            for table in (Conversation.__table__, Message.__table__, QaExtractionStaging.__table__):
                await connection.run_sync(table.create)
            monkeypatch.setattr(database, "async_session", async_sessionmaker(
                bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint",
            ))
            try:
                yield
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


async def seed_conversations():
    async with database.get_session() as session:
        # 上海时间 10 月 24 日的边界：UTC 23 日 16 点到 24 日 16 点。
        rows = [Conversation(user_id=f"test-{i}", created_at=datetime.fromisoformat(value))
                for i, value in enumerate((
                    "2026-10-23T15:59:59+00:00", "2026-10-23T16:00:00+00:00",
                    "2026-10-24T15:59:59+00:00", "2026-10-24T16:00:00+00:00",
                ))]
        session.add_all(rows)
        await session.flush()
        return [row.id for row in rows]


@pytest.mark.anyio
async def test_history_filters_inclusive_start_exclusive_end_and_optional_bounds():
    ids = await seed_conversations()
    start = datetime(2026, 10, 23, 16, tzinfo=UTC)
    end = datetime(2026, 10, 24, 16, tzinfo=UTC)
    page = conversation_repository.list_conversation_page
    assert [r.id for r in await page(start_at=start, end_at=end)] == ids[1:3]
    assert [r.id for r in await page(start_at=start)] == ids[1:]
    assert [r.id for r in await page(end_at=end)] == ids[:3]
    # 不以会话状态或是否曾抽取过作为筛选条件。
    async with database.get_session() as session:
        row = await session.get(Conversation, ids[1])
        row.status = "已结束"
    assert [r.id for r in await page()] == ids


@pytest.mark.anyio
async def test_history_keyset_pagination_has_no_missing_or_repeated_conversations():
    ids = await seed_conversations()
    page = conversation_repository.list_conversation_page
    first = await page(limit=2)
    second = await page(after_id=first[-1].id, limit=2)
    assert [r.id for r in first] == ids[:2]
    assert [r.id for r in second] == ids[2:]
    assert await page(after_id=second[-1].id) == []


@pytest.mark.anyio
async def test_batch_messages_preserve_ownership_order_and_raw_fields():
    ids = await seed_conversations()
    async with database.get_session() as session:
        messages = [
            Message(conversation_id=ids[1], role="user", content="问题 B"),
            Message(conversation_id=ids[0], role="user", content="问题 A"),
            Message(conversation_id=ids[1], role="assistant", content="回答 B"),
            Message(conversation_id=ids[0], role="tool", content="工具结果", tool_call_id="call-1"),
            Message(conversation_id=ids[2], role="user", content="范围外消息"),
        ]
        session.add_all(messages)
        await session.flush()
        expected_ids = [messages[i].id for i in (1, 3, 0, 2)]
    # repository 批量返回原始消息，角色筛选属于后续抽取业务。
    saved = await conversation_repository.list_messages_for_conversations(ids[:2])
    assert [r.id for r in saved] == expected_ids
    assert saved[1].tool_call_id == "call-1"
    assert await conversation_repository.list_messages_for_conversations([]) == []


def candidate(question="运费怎么算？", batch="batch-1", source="conv:1"):
    return QaExtractionStaging(batch_no=batch, source_ref=source, question=question, answer="满99元包邮。")


@pytest.mark.anyio
async def test_staging_insert_keeps_duplicates_sources_and_default_status():
    repo = import_module("app.db.staging_repository")
    rows = [candidate(), candidate(batch="batch-2", source="conv:2")]
    async with database.get_session() as session:
        await repo.insert_candidates(session, rows)
        assert all(row.id is not None for row in rows)
    async with database.get_session() as session:
        result = await repo.list_candidates(session)
        assert result["total"] == 2
        assert [r.source_ref for r in result["items"]] == ["conv:2", "conv:1"]
        assert [r.status for r in result["items"]] == ["extracted", "extracted"]


@pytest.mark.anyio
async def test_staging_filters_batch_and_status_with_pagination_and_total():
    repo = import_module("app.db.staging_repository")
    rows = [candidate(str(i), batch="target" if i < 3 else "other") for i in range(4)]
    async with database.get_session() as session:
        await repo.insert_candidates(session, rows)
        await repo.set_candidate_status(session, [r.id for r in rows[:2]], "kept")
        await repo.set_candidate_status(session, [], "kept")
    async with database.get_session() as session:
        result = await repo.list_candidates(session, status="kept", batch_no="target", offset=1, limit=1)
        assert result["total"] == 2
        assert [r.id for r in result["items"]] == [rows[0].id]
        assert (await repo.list_candidates(session, status="approved"))["total"] == 0
        assert (await repo.list_candidates(session, batch_no="missing"))["items"] == []


@pytest.mark.anyio
async def test_staging_lock_update_and_caller_rollback():
    repo = import_module("app.db.staging_repository")
    row = candidate()
    async with database.get_session() as session:
        await repo.insert_candidates(session, [row])
    with pytest.raises(RuntimeError):
        async with database.get_session() as session:
            locked = await repo.get_candidate_for_update(session, row.id)
            assert locked.id == row.id
            await repo.set_candidate_status(session, [row.id], "approved")
            await repo.insert_candidates(session, [candidate("应回滚")])
            raise RuntimeError("模拟业务失败")
    async with database.get_session() as session:
        assert (await repo.get_candidate_for_update(session, row.id)).status == "extracted"
        assert await repo.get_candidate_for_update(session, row.id + 100) is None
        assert (await repo.list_candidates(session))["total"] == 1
        await repo.set_candidate_status(session, [row.id], "rejected")
    async with database.get_session() as session:
        assert (await session.get(QaExtractionStaging, row.id)).status == "rejected"


@pytest.mark.anyio
async def test_staging_rejects_invalid_database_state_and_rolls_back_batch():
    repo = import_module("app.db.staging_repository")
    with pytest.raises(IntegrityError):
        async with database.get_session() as session:
            await repo.insert_candidates(session, [candidate()])
            bad = candidate("非法状态")
            bad.status = "unknown"
            await repo.insert_candidates(session, [bad])
    async with database.get_session() as session:
        assert list(await session.scalars(select(QaExtractionStaging))) == []


@pytest.mark.anyio
async def test_candidate_lock_refreshes_cached_status_and_blocks_other_writers():
    repo = import_module("app.db.staging_repository")
    engine = create_async_engine(settings.database_url)
    schema = f"test_staging_lock_{uuid4().hex}"
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        # 并发连接必须看到已提交的独立测试表，不能共用外层回滚事务。
        async with engine.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            await connection.run_sync(QaExtractionStaging.__table__.create)
        async with sessions.begin() as session:
            await session.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            row = candidate()
            row.status = "kept"
            await repo.insert_candidates(session, [row])
            candidate_id = row.id

        async with sessions.begin() as first:
            await first.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            cached = await first.get(QaExtractionStaging, candidate_id)
            assert cached.status == "kept"
            async with sessions.begin() as other:
                await other.execute(text(f'SET LOCAL search_path TO "{schema}"'))
                await other.execute(update(QaExtractionStaging).where(
                    QaExtractionStaging.id == candidate_id,
                ).values(status="approved"))
            # 即使当前 session 缓存了旧对象，拿锁后也必须以数据库最新状态为准。
            locked = await repo.get_candidate_for_update(first, candidate_id)
            assert locked.status == "approved"
            statement = select(QaExtractionStaging).where(
                QaExtractionStaging.id == candidate_id,
            ).with_for_update(nowait=True)
            async with sessions.begin() as other:
                await other.execute(text(f'SET LOCAL search_path TO "{schema}"'))
                with pytest.raises(DBAPIError) as error:
                    async with other.begin_nested():
                        await other.execute(statement)
                assert error.value.orig.sqlstate == "55P03"
        # 第一段事务结束后锁自动释放，另一连接可以立即取得它。
        async with sessions.begin() as other:
            await other.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            assert (await other.scalar(statement)).id == candidate_id
    finally:
        async with engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await engine.dispose()
