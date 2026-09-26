from uuid import uuid4

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db import session as database
from app.db.models import Conversation
from app.db.session import async_session, engine, get_session


def test_database_engine_uses_configured_postgresql() -> None:
    assert engine.url.drivername == "postgresql+asyncpg"
    assert engine.url.database == "douzi"


def test_async_session_creates_database_session() -> None:
    session = async_session()

    assert isinstance(session, AsyncSession)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def user_id(monkeypatch, anyio_backend):
    test_engine = create_async_engine(engine.url)
    monkeypatch.setattr(database, "async_session", async_sessionmaker(test_engine, expire_on_commit=False))
    user_id = f"test-session-{uuid4().hex}"
    try:
        yield user_id
    finally:
        async with test_engine.begin() as connection:
            await connection.execute(delete(Conversation).where(Conversation.user_id == user_id))
        await test_engine.dispose()


@pytest.mark.anyio
async def test_get_session_commits_on_success(user_id):
    async with get_session() as session:
        conversation = Conversation(user_id=user_id)
        session.add(conversation)
    assert conversation.id is not None
    async with get_session() as session:
        assert await session.get(Conversation, conversation.id) is not None


@pytest.mark.anyio
async def test_get_session_rolls_back_flushed_changes(user_id):
    with pytest.raises(RuntimeError, match="模拟失败"):
        async with get_session() as session:
            session.add(Conversation(user_id=user_id))
            await session.flush()
            raise RuntimeError("模拟失败")
    async with get_session() as session:
        assert await session.scalar(select(Conversation).where(Conversation.user_id == user_id)) is None


@pytest.mark.anyio
async def test_get_session_propagates_commit_failure(user_id):
    with pytest.raises(IntegrityError):
        async with get_session() as session:
            session.add(Conversation(user_id=user_id, status="invalid"))
    async with get_session() as session:
        assert await session.scalar(select(Conversation).where(Conversation.user_id == user_id)) is None
