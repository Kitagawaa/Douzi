from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Conversation(Base):
    """一次客服会话。"""

    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint(
            "status IN ('进行中', '已转人工', '已结束')",
            name="ck_conversations_status",
        ),
        Index("idx_conversations_user_id", "user_id"),
    )

    # 会话主键
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    # 用户标识
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # 会话处理状态
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="进行中"
    )
    # 创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # 最后更新时间
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class Message(Base):
    """会话中的一条用户、助手或工具消息。"""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'tool')",
            name="ck_messages_role",
        ),
        Index("idx_messages_conversation_id", "conversation_id"),
    )

    # 消息主键
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    # 所属会话
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), nullable=False
    )
    # 消息角色
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    # 消息正文
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    # assistant 消息发出的工具调用申请
    tool_calls: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    # tool 消息对应的工具调用编号
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # 创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Ticket(Base):
    """需要人工客服处理的工单。"""

    __tablename__ = "tickets"
    __table_args__ = (
        CheckConstraint(
            "ticket_type IN ('售后', '投诉', '咨询', '退款')",
            name="ck_tickets_type",
        ),
        CheckConstraint(
            "status IN ('待处理', '已处理')",
            name="ck_tickets_status",
        ),
        Index("idx_tickets_conversation_id", "conversation_id"),
    )

    # 工单编号
    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    # 关联会话
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), nullable=False
    )
    # 问题描述
    description: Mapped[str] = mapped_column(Text, nullable=False)
    # 工单类型
    ticket_type: Mapped[str] = mapped_column(String(16), nullable=False)
    # 工单状态
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="待处理"
    )
    # 创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # 最后更新时间
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
