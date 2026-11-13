from importlib import import_module
from uuid import uuid4

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from app.common.config import settings
from app.db import models


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def connection(anyio_backend):
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as conn:
            transaction = await conn.begin()
            try:
                schema = f"test_low_confidence_{uuid4().hex}"
                await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
                await conn.execute(text(f'SET LOCAL search_path TO "{schema}"'))
                await conn.execute(text("CREATE TABLE conversations (id BIGINT PRIMARY KEY)"))
                await conn.execute(text("INSERT INTO conversations VALUES (1)"))
                yield conn
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


async def migrate(connection, direction="upgrade", revision="0006_create_low_confidence_questions"):
    migration = import_module(f"migrations.versions.{revision}")
    def apply(sync_connection):
        with Operations.context(MigrationContext.configure(sync_connection)):
            getattr(migration, direction)()
    await connection.run_sync(apply)


@pytest.mark.anyio
async def test_no_hit_defaults_allow_repeated_questions_and_optional_conversation(connection):
    await migrate(connection)
    for cid in (1, None):
        await connection.execute(insert(models.LowConfidenceQuestion).values(
            conversation_id=cid, raw_question="那这个呢？", reason="无命中", threshold=.3,
        ))
    rows = (await connection.execute(text("SELECT * FROM low_confidence_questions ORDER BY id"))).all()
    assert len(rows) == 2
    for row in rows:
        assert row.raw_question == "那这个呢？"
        assert row.source == "retrieval_low_conf"
        assert row.top_score is None
        assert row.retrieved_chunks == []
        assert row.created_at.utcoffset() is not None
    assert rows[0].id != rows[1].id
    indexes = await connection.scalar(text("SELECT count(*) FROM pg_indexes WHERE schemaname=current_schema() "
        "AND tablename='low_confidence_questions' AND indexname='idx_low_confidence_created_at'"))
    assert indexes == 1


@pytest.mark.anyio
async def test_low_score_persists_score_threshold_and_evidence_snapshot(connection):
    await migrate(connection)
    snapshot = [{"chunk_id": 87, "section_path": "会员 / 运费", "question": "免邮规则", "answer": "当时原文", "score": .21}]
    await connection.execute(insert(models.LowConfidenceQuestion).values(
        conversation_id=1, raw_question="免邮能抵吗？", reason="最高精排分低于门槛",
        top_score=.21, threshold=.3, retrieved_chunks=snapshot,
    ))
    snapshot[0]["answer"] = "后续修改"
    row = (await connection.execute(text("SELECT * FROM low_confidence_questions"))).one()
    assert row.retrieved_chunks[0]["answer"] == "当时原文"
    assert row.top_score == pytest.approx(.21)
    assert row.threshold == pytest.approx(.3)
    assert row.conversation_id == 1


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", [
    {"threshold": None}, {"raw_question": None}, {"reason": None},
    {"retrieved_chunks": None}, {"conversation_id": 999},
])
async def test_table_rejects_invalid_required_values_and_missing_conversation(connection, invalid):
    await migrate(connection)
    values = dict(raw_question="问题", reason="无命中", threshold=.3)
    values.update(invalid)
    with pytest.raises(IntegrityError):
        async with connection.begin_nested():
            await connection.execute(insert(models.LowConfidenceQuestion).values(**values))


@pytest.mark.anyio
async def test_migration_can_downgrade_and_rebuild_without_changing_conversations(connection):
    await migrate(connection)
    await migrate(connection, "downgrade")
    assert await connection.scalar(text("SELECT to_regclass('low_confidence_questions')")) is None
    assert await connection.scalar(text("SELECT count(*) FROM conversations")) == 1
    await migrate(connection)
    assert await connection.scalar(text("SELECT count(*) FROM low_confidence_questions")) == 0


@pytest.mark.anyio
async def test_answer_feedback_migration_preserves_old_data_and_accepts_null_snapshot(connection):
    await connection.execute(text("CREATE TABLE messages (id BIGINT PRIMARY KEY)"))
    await connection.execute(text("INSERT INTO messages VALUES (2)"))
    await migrate(connection)
    table = models.LowConfidenceQuestion
    await connection.execute(insert(table).values(
        conversation_id=1, raw_question="旧问题", reason="低分", threshold=.15,
    ))
    revision = "0010_add_answer_feedback"
    await migrate(connection, revision=revision)
    assert (await connection.execute(text("SELECT reply_context FROM messages WHERE id = 2"))).one() == (None,)
    feedback = insert(table).values(
        conversation_id=1, raw_question="新问题", source="user_feedback", reason="用户反馈未解决",
        threshold=None, retrieved_chunks=None, answer_message_id=2,
    )
    await connection.execute(feedback)
    with pytest.raises(IntegrityError):
        async with connection.begin_nested():
            await connection.execute(feedback)
    rows = (await connection.execute(
        select(table.threshold, table.retrieved_chunks, table.answer_message_id).order_by(table.id)
    )).all()
    assert rows == [(.15, [], None), (None, None, 2)]
    await migrate(connection, "downgrade", revision)
    rows = (await connection.execute(text(
        "SELECT threshold, retrieved_chunks FROM low_confidence_questions ORDER BY id"
    ))).all()
    assert rows == [(.15, []), (0, [])]
