from datetime import UTC, datetime, timedelta
from secrets import token_hex

from sqlalchemy import JSON, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from app.db.models import Conversation, ConversationSummary, Message, Ticket
from app.db.session import get_session


CONVERSATION_TIMEOUT = timedelta(minutes=30)


async def create_conversation(user_id: str) -> Conversation:
    """创建一条客服会话。"""
    conversation = Conversation(user_id=user_id)
    async with get_session() as session:
        session.add(conversation)
    return conversation


async def get_conversation(conversation_id: int) -> Conversation | None:
    """根据会话编号查询会话。"""
    async with get_session() as session:
        return await session.get(Conversation, conversation_id)


async def touch_conversation(conversation_id: int) -> None:
    """刷新会话的最后活动时间。"""
    async with get_session() as session:
        conversation = await session.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError(f"会话不存在：{conversation_id}")
        conversation.updated_at = datetime.now(UTC)


async def resolve_conversation(
    user_id: str,
    conversation_id: int | None,
) -> Conversation:
    """沿用有效会话，或关闭超时会话并创建新会话。"""
    now = datetime.now(UTC)

    async with get_session() as session:
        conversation = None
        if conversation_id is not None:
            conversation = await session.get(
                Conversation,
                conversation_id,
                with_for_update=True,
            )

        if conversation is None:
            conversation = Conversation(user_id=user_id)
            session.add(conversation)
            return conversation

        if conversation.user_id != user_id:
            raise PermissionError("会话不属于当前用户。")

        if (
            conversation.status == "已结束"
            or now - conversation.updated_at >= CONVERSATION_TIMEOUT
        ):
            conversation.status = "已结束"
            replacement = Conversation(user_id=user_id)
            session.add(replacement)
            return replacement

        conversation.updated_at = now
        return conversation


async def add_message(
    conversation_id: int,
    role: str,
    content: str | None,
    tool_calls: list[dict] | None = None,
    tool_call_id: str | None = None,
    *,
    reply_context: dict | None = None,
) -> Message:
    """保存一条用户、助手或工具消息。"""
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
        reply_context=reply_context,
    )
    async with get_session() as session:
        session.add(message)
    return message


async def get_answer_for_feedback(user_id: str, answer_id: int) -> tuple[Message, Message] | None:
    """查找用户自己的最终答复及对应的原始消息。"""
    async with get_session() as session:
        answer = await session.scalar(select(Message).join(Conversation).where(
            Message.id == answer_id, Message.role == "assistant", Conversation.user_id == user_id,
        ))
        if answer is None or not answer.content or answer.tool_calls:
            return None
        query = select(Message).where(
            Message.conversation_id == answer.conversation_id, Message.role == "user",
            Message.id < answer.id, Message.content != "",
        )
        if answer.reply_context is not None:
            question = await session.scalar(query.where(Message.id == answer.reply_context["turn_id"]))
        else:
            # 旧答复仅在上一条最终答复之后找原话，避免把选单确认关联到更早一轮。
            previous = await session.scalar(select(func.max(Message.id)).where(
                Message.conversation_id == answer.conversation_id, Message.id < answer.id,
                Message.role == "assistant", Message.content != "",
                or_(Message.tool_calls.is_(None), Message.tool_calls == JSON.NULL, Message.tool_calls == []),
            ))
            recent = (await session.scalars(query.where(Message.id > (previous or 0)).order_by(Message.id.desc()))).all()
            question = recent[0] if recent else None
            for original in recent[1:]:
                if not (question.content.startswith("已选择模拟订单 ") or
                        question.content in ("确认提交工单。", "取消提交工单。")):
                    break
                question = original
        return (answer, question) if question is not None else None


async def list_messages(conversation_id: int) -> list[Message]:
    """按照写入顺序读取一次会话的全部消息。"""
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id)
    )
    async with get_session() as session:
        result = await session.scalars(statement)
        return list(result)


async def list_conversation_previews(user_id: str) -> list[dict]:
    """按最近活动列出用户的会话，并取首条用户消息作为预览。"""
    preview = (
        select(func.substr(Message.content, 1, 50))
        .where(Message.conversation_id == Conversation.id, Message.role == "user")
        .order_by(Message.id)
        .limit(1)
        .scalar_subquery()
    )
    statement = (
        select(Conversation.id, preview.label("preview"))
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
    )
    async with get_session() as session:
        return [dict(row) for row in (await session.execute(statement)).mappings()]


async def list_visible_messages(conversation_id: int) -> list[dict]:
    """按原顺序返回用户消息和客服最终答复。"""
    statement = (
        select(Message.id, Message.role, Message.content)
        .where(
            Message.conversation_id == conversation_id,
            Message.role.in_(("user", "assistant")),
            Message.content != "",
            or_(Message.tool_calls.is_(None), Message.tool_calls == JSON.NULL, Message.tool_calls == []),
        )
        .order_by(Message.id)
    )
    async with get_session() as session:
        return [dict(row) for row in (await session.execute(statement)).mappings()]


async def update_layer1_from(conversation_id: int, msg_id: int) -> None:
    """推进最近层的前置边界，不修改原始消息和用户活动时间。"""
    async with get_session() as session:
        conversation = await session.get(Conversation, conversation_id, with_for_update=True)
        if conversation is None:
            raise ValueError(f"会话不存在：{conversation_id}")
        if msg_id < max(conversation.layer1_from_msg_id or 0, conversation.summary_upto_msg_id or 0):
            raise ValueError("分层边界不能后退。")
        await session.execute(update(Conversation).where(Conversation.id == conversation_id).values(
            layer1_from_msg_id=msg_id, updated_at=conversation.updated_at,
        ))


async def list_summary_segments(
    conversation_id: int, limit: int | None = None,
) -> list[ConversationSummary]:
    """读取全部或最近几段摘要，按段号从早到晚返回。"""
    statement = select(ConversationSummary).where(
        ConversationSummary.conversation_id == conversation_id,
    ).order_by(ConversationSummary.seq.desc())
    if limit is not None:
        if limit < 1:
            raise ValueError("摘要段数必须为正整数。")
        statement = statement.limit(limit)
    async with get_session() as session:
        rows = list(await session.scalars(statement))
        return rows[::-1]


async def append_summary_segment(
    conversation_id: int, from_msg_id: int, upto_msg_id: int, content: str,
    *, inject_segments: int = 3,
) -> int:
    """追加一段摘要，同一事务内更新近期摘要文本和覆盖边界，返回段号。"""
    if from_msg_id < 1 or upto_msg_id < from_msg_id:
        raise ValueError("摘要消息范围无效。")
    if not content.strip():
        raise ValueError("摘要正文不能为空。")
    if inject_segments < 1:
        raise ValueError("摘要段数必须为正整数。")

    async with get_session() as session:
        # 同一会话串行分配段号，取锁后再判断范围是否已被其他任务保存。
        conversation = await session.get(Conversation, conversation_id, with_for_update=True)
        if conversation is None:
            raise ValueError(f"会话不存在：{conversation_id}")
        if from_msg_id <= (conversation.summary_upto_msg_id or 0):
            raise ValueError("摘要范围与已保存历史重叠。")
        if upto_msg_id > (conversation.layer1_from_msg_id or 0):
            raise ValueError("摘要范围超出中间层。")
        latest_seq = await session.scalar(select(ConversationSummary.seq).where(
            ConversationSummary.conversation_id == conversation_id,
        ).order_by(ConversationSummary.seq.desc()).limit(1))
        seq = (latest_seq or 0) + 1
        session.add(ConversationSummary(
            conversation_id=conversation_id, seq=seq,
            from_msg_id=from_msg_id, upto_msg_id=upto_msg_id, content=content,
        ))
        await session.flush()
        recent = list(await session.scalars(select(ConversationSummary.content).where(
            ConversationSummary.conversation_id == conversation_id,
        ).order_by(ConversationSummary.seq.desc()).limit(inject_segments)))
        # 后台整理不算用户活动，也不覆盖期间已经推进的最近层边界。
        await session.execute(update(Conversation).where(Conversation.id == conversation_id).values(
            summary="\n".join(reversed(recent)), summary_upto_msg_id=upto_msg_id,
            updated_at=conversation.updated_at,
        ))
    return seq


async def list_conversation_page(
    *, start_at: datetime | None = None, end_at: datetime | None = None,
    after_id: int = 0, limit: int = 100,
) -> list[Conversation]:
    """按 ID 分页读取指定时间范围的会话，不维护已抽取标记。"""
    statement = select(Conversation).where(Conversation.id > after_id)
    # 日期转换由调用方负责；数据库使用左闭右开的时间范围。
    if start_at is not None:
        statement = statement.where(Conversation.created_at >= start_at)
    if end_at is not None:
        statement = statement.where(Conversation.created_at < end_at)
    async with get_session() as session:
        return list(await session.scalars(statement.order_by(Conversation.id).limit(limit)))


async def list_messages_for_conversations(conversation_ids: list[int]) -> list[Message]:
    """一次查询一页会话的原始消息，角色与内容筛选交给业务层。"""
    if not conversation_ids:
        return []
    statement = select(Message).where(Message.conversation_id.in_(conversation_ids)).order_by(
        Message.conversation_id, Message.id,
    )
    async with get_session() as session:
        return list(await session.scalars(statement))


def _generate_ticket_no() -> str:
    """生成便于识别且不易重复的工单编号。"""
    timestamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
    return f"T{timestamp}{token_hex(2).upper()}"


async def create_ticket(
    conversation_id: int,
    description: str,
    ticket_type: str,
    *, tool_call_id: str | None = None,
) -> Ticket:
    """创建工单，保留会话当前的处理状态。"""
    async with get_session() as session:
        conversation = await session.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError(f"会话不存在：{conversation_id}")

        values = dict(
            ticket_no=_generate_ticket_no(),
            conversation_id=conversation_id,
            description=description,
            ticket_type=ticket_type,
            tool_call_id=tool_call_id,
        )
        if tool_call_id is None:
            ticket = Ticket(**values)
            session.add(ticket)
        else:
            # 同一调用只插入一次，并发提交或恢复重放时返回原工单。
            ticket = await session.scalar(insert(Ticket).values(**values).on_conflict_do_nothing(
                constraint="uk_tickets_tool_call",
            ).returning(Ticket))
            if ticket is None:
                ticket = (await session.scalars(select(Ticket).where(
                    Ticket.conversation_id == conversation_id, Ticket.tool_call_id == tool_call_id,
                ))).one()

    return ticket


async def get_ticket(ticket_no: str) -> Ticket | None:
    """根据工单编号查询工单。"""
    async with get_session() as session:
        return await session.get(Ticket, ticket_no)
