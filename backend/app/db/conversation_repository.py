from datetime import UTC, datetime, timedelta
from secrets import token_hex

from sqlalchemy import select

from app.db.models import Conversation, Message, Ticket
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
) -> Message:
    """保存一条用户、助手或工具消息。"""
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
    )
    async with get_session() as session:
        session.add(message)
    return message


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
) -> Ticket:
    """创建工单，并在同一事务中把会话标记为已转人工。"""
    async with get_session() as session:
        conversation = await session.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError(f"会话不存在：{conversation_id}")

        ticket = Ticket(
            ticket_no=_generate_ticket_no(),
            conversation_id=conversation_id,
            description=description,
            ticket_type=ticket_type,
        )
        session.add(ticket)
        conversation.status = "已转人工"

    return ticket


async def get_ticket(ticket_no: str) -> Ticket | None:
    """根据工单编号查询工单。"""
    async with get_session() as session:
        return await session.get(Ticket, ticket_no)
