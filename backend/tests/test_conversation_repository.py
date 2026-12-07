import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, text, update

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
async def test_conversation_history_api_lists_own_chats_and_visible_messages() -> None:
    from main import app

    user_id = f"test-history-{uuid4().hex}"
    older = await conversation_repository.create_conversation(user_id)
    newer = await conversation_repository.create_conversation(user_id)
    other = await conversation_repository.create_conversation(user_id + "-other")
    try:
        first_question = "最早的问题" * 12
        first = await conversation_repository.add_message(older.id, "user", first_question)
        await conversation_repository.add_message(older.id, "assistant", "正在查单", tool_calls=[{"id": "call-1"}])
        await conversation_repository.add_message(older.id, "tool", "工具原始结果", tool_call_id="call-1")
        reply = await conversation_repository.add_message(older.id, "assistant", "订单已签收。")
        followup = await conversation_repository.add_message(older.id, "user", "追问")
        await conversation_repository.add_message(newer.id, "user", "新会话的问题")
        params = {"user_id": user_id}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            previews = await client.get("/api/conversations", params=params)
            assert previews.status_code == 200
            assert previews.json() == [
                {"id": newer.id, "preview": "新会话的问题"},
                {"id": older.id, "preview": first_question[:50]},
            ]
            history = await client.get(f"/api/conversations/{older.id}/messages", params=params)
            assert history.status_code == 200
            assert history.json() == [
                {"id": first.id, "role": "user", "content": first_question},
                {"id": reply.id, "role": "assistant", "content": "订单已签收。"},
                {"id": followup.id, "role": "user", "content": "追问"},
            ]
            forbidden = await client.get(f"/api/conversations/{other.id}/messages", params=params)
            assert forbidden.status_code == 404
    finally:
        ids = [older.id, newer.id, other.id]
        async with get_session() as session:
            await session.execute(delete(Message).where(Message.conversation_id.in_(ids)))
            await session.execute(delete(Conversation).where(Conversation.id.in_(ids)))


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
        current = await conversation_repository.get_conversation(conversation.id)

        assert saved_ticket is not None
        assert saved_ticket.conversation_id == conversation.id
        assert current is not None
        assert current.status == "进行中"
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


@pytest.fixture
async def context_history():
    conversation = await conversation_repository.create_conversation(f"test-context-{uuid4().hex}")
    try:
        messages = []
        for index in range(8):
            messages.append(await conversation_repository.add_message(
                conversation.id, "user" if index % 2 == 0 else "assistant", f"原文{index}",
            ))
        # 准备已降级的历史和较早的活动时间，检查后台写入不会延长会话有效期。
        async with get_session() as session:
            await session.execute(text(
                "UPDATE conversations SET layer1_from_msg_id=:upto, updated_at=:activity WHERE id=:id"
            ), {"upto": messages[-1].id, "activity": conversation.updated_at, "id": conversation.id})
        yield conversation, messages
    finally:
        async with get_session() as session:
            await session.execute(text("DELETE FROM conversation_summaries WHERE conversation_id=:id"),
                                  {"id": conversation.id})
            await session.execute(delete(Message).where(Message.conversation_id == conversation.id))
            await session.execute(delete(Conversation).where(Conversation.id == conversation.id))


@pytest.mark.anyio
async def test_summary_segments_append_and_project_recent_three_without_changing_history(context_history):
    conversation, messages = context_history
    initial = await conversation_repository.get_conversation(conversation.id)
    assert initial.summary is initial.summary_upto_msg_id is None
    assert await conversation_repository.list_summary_segments(conversation.id) == []
    for index in range(4):
        seq = await conversation_repository.append_summary_segment(
            conversation.id, messages[index * 2].id, messages[index * 2 + 1].id, f"摘要{index + 1}",
        )
        assert seq == index + 1

    segments = await conversation_repository.list_summary_segments(conversation.id)
    assert [row.content for row in segments] == ["摘要1", "摘要2", "摘要3", "摘要4"]
    assert [row.seq for row in segments] == [1, 2, 3, 4]
    assert [(row.from_msg_id, row.upto_msg_id) for row in segments] == [
        (messages[0].id, messages[1].id), (messages[2].id, messages[3].id),
        (messages[4].id, messages[5].id), (messages[6].id, messages[7].id),
    ]
    assert all(row.created_at.utcoffset() is not None for row in segments)
    recent = await conversation_repository.list_summary_segments(conversation.id, limit=3)
    assert [row.content for row in recent] == ["摘要2", "摘要3", "摘要4"]
    assert await conversation_repository.list_summary_segments(-1) == []
    saved = await conversation_repository.get_conversation(conversation.id)
    assert saved.summary == "摘要2\n摘要3\n摘要4"
    assert saved.summary_upto_msg_id == saved.layer1_from_msg_id == messages[-1].id
    assert saved.updated_at == conversation.updated_at
    originals = await conversation_repository.list_messages(conversation.id)
    assert [(row.id, row.content) for row in originals] == [(row.id, row.content) for row in messages]


@pytest.mark.anyio
async def test_layer_boundary_moves_forward_without_changing_summary_or_activity(context_history):
    conversation, messages = context_history
    newer = await conversation_repository.add_message(conversation.id, "user", "下一轮")
    await conversation_repository.update_layer1_from(conversation.id, newer.id)
    saved = await conversation_repository.get_conversation(conversation.id)
    assert saved.layer1_from_msg_id == newer.id
    assert saved.summary is saved.summary_upto_msg_id is None
    assert saved.updated_at == conversation.updated_at
    with pytest.raises(ValueError):
        await conversation_repository.update_layer1_from(conversation.id, messages[-1].id)
    assert (await conversation_repository.get_conversation(conversation.id)).layer1_from_msg_id == newer.id


@pytest.mark.anyio
async def test_failed_summary_save_rolls_back_segment_projection_and_boundary(context_history, monkeypatch):
    conversation, messages = context_history
    await conversation_repository.append_summary_segment(conversation.id, messages[0].id, messages[1].id, "旧摘要")

    @asynccontextmanager
    async def failing_session():
        async with get_session() as session:
            yield session
            await session.flush()
            raise RuntimeError("提交前失败")

    with monkeypatch.context() as patch:
        patch.setattr(conversation_repository, "get_session", failing_session)
        with pytest.raises(RuntimeError, match="提交前失败"):
            await conversation_repository.append_summary_segment(conversation.id, messages[2].id, messages[3].id, "新摘要")

    saved = await conversation_repository.get_conversation(conversation.id)
    assert saved.summary == "旧摘要"
    assert saved.summary_upto_msg_id == messages[1].id
    assert saved.layer1_from_msg_id == messages[-1].id
    assert [row.content for row in await conversation_repository.list_summary_segments(conversation.id)] == ["旧摘要"]


@pytest.mark.anyio
async def test_concurrent_summary_of_same_range_is_saved_once(context_history):
    conversation, messages = context_history
    results = await asyncio.gather(*[
        conversation_repository.append_summary_segment(conversation.id, messages[0].id, messages[1].id, "摘要")
        for _ in range(2)
    ], return_exceptions=True)
    assert results.count(1) == 1
    assert sum(isinstance(result, ValueError) for result in results) == 1
    rows = await conversation_repository.list_summary_segments(conversation.id)
    assert len(rows) == 1 and rows[0].seq == 1
    assert (await conversation_repository.get_conversation(conversation.id)).summary == "摘要"


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", ["reversed", "overlap", "past_layer2", "empty"])
async def test_invalid_summary_does_not_change_saved_progress(context_history, invalid):
    conversation, messages = context_history
    await conversation_repository.append_summary_segment(conversation.id, messages[0].id, messages[1].id, "旧摘要")
    start, end, content = messages[2].id, messages[3].id, "新摘要"
    if invalid == "reversed":
        start, end = end, start
    elif invalid == "overlap":
        start = messages[1].id
    elif invalid == "past_layer2":
        end = messages[-1].id + 1
    else:
        content = " \n"
    with pytest.raises(ValueError):
        await conversation_repository.append_summary_segment(conversation.id, start, end, content)
    saved = await conversation_repository.get_conversation(conversation.id)
    assert saved.summary == "旧摘要" and saved.summary_upto_msg_id == messages[1].id
    assert len(await conversation_repository.list_summary_segments(conversation.id)) == 1


@pytest.mark.anyio
async def test_context_writes_reject_missing_conversation():
    with pytest.raises(ValueError, match="会话不存在"):
        await conversation_repository.update_layer1_from(-1, 1)
    with pytest.raises(ValueError, match="会话不存在"):
        await conversation_repository.append_summary_segment(-1, 1, 2, "摘要")
