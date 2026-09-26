from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import delete, update

from app.db import conversation_repository
from app.db.models import Conversation, Message, Ticket
from app.db.session import get_session, engine


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    """数据库测试共享同一个事件循环，避免跨循环复用 asyncpg 连接。"""
    return "asyncio"


@pytest.fixture(scope="module", autouse=True)
async def database_engine_lifecycle(anyio_backend: str):
    """在 Repository 测试结束后释放异步连接池。"""
    yield
    await engine.dispose()


async def delete_conversations(user_id: str) -> None:
    """清理当前测试创建且没有关联数据的会话。"""
    async with get_session() as session:
        await session.execute(
            delete(Conversation).where(Conversation.user_id == user_id)
        )


@pytest.mark.anyio
async def test_repository_persists_conversation_messages_and_ticket() -> None:
    user_id = f"test-{uuid4().hex}"
    conversation = await conversation_repository.create_conversation(user_id)

    try:
        assert await conversation_repository.get_conversation(conversation.id) is not None

        message = await conversation_repository.add_message(
            conversation.id,
            role="user",
            content="我要联系人工客服",
        )
        messages = await conversation_repository.list_messages(conversation.id)
        assert [item.id for item in messages] == [message.id]

        ticket = await conversation_repository.create_ticket(
            conversation.id,
            description="用户要求人工处理",
            ticket_type="咨询",
        )
        saved_ticket = await conversation_repository.get_ticket(ticket.ticket_no)
        transferred = await conversation_repository.get_conversation(conversation.id)

        assert saved_ticket is not None
        assert saved_ticket.conversation_id == conversation.id
        assert transferred is not None
        assert transferred.status == "已转人工"
    finally:
        async with get_session() as session:
            await session.execute(
                delete(Ticket).where(Ticket.conversation_id == conversation.id)
            )
            await session.execute(
                delete(Message).where(Message.conversation_id == conversation.id)
            )
            await session.execute(
                delete(Conversation).where(Conversation.id == conversation.id)
            )


@pytest.mark.anyio
async def test_resolve_conversation_creates_one_without_an_id() -> None:
    user_id = f"test-{uuid4().hex}"

    try:
        conversation = await conversation_repository.resolve_conversation(user_id, None)

        assert conversation.user_id == user_id
        assert conversation.status == "进行中"
    finally:
        await delete_conversations(user_id)


@pytest.mark.anyio
async def test_resolve_conversation_reuses_and_touches_a_recent_one() -> None:
    user_id = f"test-{uuid4().hex}"
    conversation = await conversation_repository.create_conversation(user_id)
    previous_activity = datetime.now(UTC) - timedelta(minutes=5)

    try:
        async with get_session() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation.id)
                .values(updated_at=previous_activity)
            )

        resolved = await conversation_repository.resolve_conversation(user_id, conversation.id)

        assert resolved.id == conversation.id
        assert resolved.updated_at > previous_activity
    finally:
        await delete_conversations(user_id)


@pytest.mark.anyio
async def test_resolve_conversation_replaces_an_expired_one() -> None:
    user_id = f"test-{uuid4().hex}"
    conversation = await conversation_repository.create_conversation(user_id)

    try:
        async with get_session() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation.id)
                .values(updated_at=datetime.now(UTC) - timedelta(minutes=31))
            )

        resolved = await conversation_repository.resolve_conversation(user_id, conversation.id)
        expired = await conversation_repository.get_conversation(conversation.id)

        assert resolved.id != conversation.id
        assert expired is not None
        assert expired.status == "已结束"
    finally:
        await delete_conversations(user_id)


@pytest.mark.anyio
async def test_resolve_conversation_rejects_another_users_conversation() -> None:
    owner_id = f"test-{uuid4().hex}"
    conversation = await conversation_repository.create_conversation(owner_id)

    try:
        with pytest.raises(PermissionError, match="不属于当前用户"):
            await conversation_repository.resolve_conversation("another-user", conversation.id)
    finally:
        await delete_conversations(owner_id)


@pytest.mark.anyio
async def test_touch_conversation_refreshes_updated_at() -> None:
    user_id = f"test-{uuid4().hex}"
    conversation = await conversation_repository.create_conversation(user_id)
    previous_activity = datetime.now(UTC) - timedelta(minutes=5)

    try:
        async with get_session() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation.id)
                .values(updated_at=previous_activity)
            )

        await conversation_repository.touch_conversation(conversation.id)
        refreshed = await conversation_repository.get_conversation(conversation.id)

        assert refreshed is not None
        assert refreshed.updated_at > previous_activity
    finally:
        await delete_conversations(user_id)
