from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.db import session as database
from app.db.models import LowConfidenceQuestion


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.fixture
async def isolated_database(anyio_backend, monkeypatch):
    # 独立 schema 支持真实提交和跨连接读取，不写入业务表。
    schema = f'test_lcq_repository_{uuid4().hex}'
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(settings.database_url, connect_args={'server_settings': {'search_path': schema}})
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            await connection.execute(text('CREATE TABLE conversations (id BIGINT PRIMARY KEY)'))
            await connection.execute(text('INSERT INTO conversations VALUES (1)'))
            await connection.run_sync(LowConfidenceQuestion.__table__.create)
        monkeypatch.setattr(database, 'async_session', async_sessionmaker(engine, expire_on_commit=False))
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize('conversation_id,score', [(1, .21), (None, None)])
async def test_add_question_commits_original_question_and_snapshot(isolated_database, conversation_id, score):
    from app.db.low_confidence_repository import add_question
    chunks = [] if score is None else [{'chunk_id': 87, 'source_file': '售后.md',
        'section_path': '退货', 'question': '退货规则', 'answer': '原文', 'score': .21}]
    values = dict(conversation_id=conversation_id, raw_question='  那这个呢？  ',
                  reason='证据不足', top_score=score, threshold=.3, retrieved_chunks=chunks)
    await add_question(**values)
    await add_question(**values)
    async with isolated_database.connect() as connection:
        rows = (await connection.execute(text('SELECT * FROM low_confidence_questions ORDER BY id'))).mappings().all()
    assert len(rows) == 2  # 同样的问题按事件记录，不去重。
    assert rows[0]['id'] != rows[1]['id']
    for row in rows:
        assert {key: row[key] for key in values} == values
        assert row['source'] == 'retrieval_low_conf'
        assert row['created_at'].utcoffset() is not None


@pytest.mark.anyio
async def test_add_question_rolls_back_failure_and_propagates_error(isolated_database):
    from app.db.low_confidence_repository import add_question
    values = dict(raw_question='原话', reason='无有效召回证据', top_score=None, threshold=.3, retrieved_chunks=[])
    with pytest.raises(IntegrityError):
        await add_question(conversation_id=999, **values)
    await add_question(conversation_id=1, **values)
    async with isolated_database.connect() as connection:
        assert await connection.scalar(text('SELECT count(*) FROM low_confidence_questions')) == 1
