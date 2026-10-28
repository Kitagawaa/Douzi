from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    String,
    Text,
    func,
    false,
    text,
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


class KnowledgeChunk(Base):
    """正式知识原文及来源信息。"""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        CheckConstraint("vectorize_status IN ('pending', 'done')",
                        name="ck_knowledge_chunks_vectorize_status"),
        Index("idx_knowledge_chunks_category", "category"),
        Index("idx_knowledge_chunks_source_file", "source_file"),
        Index("uq_knowledge_chunks_source_file_fingerprint", "source_file", "fingerprint", unique=True),
        Index("idx_knowledge_chunks_vectorize_status", "vectorize_status"),
        {"comment": "知识库 chunk 原文权威源"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True, comment='chunk 主键，与 Milvus 集合主键对齐')
    category: Mapped[str] = mapped_column(String(255), comment='分类或上级标题路径，参与向量化')
    fingerprint: Mapped[str] = mapped_column(String(64), comment="切块内容指纹，仅用于入库查重")
    source_file: Mapped[str | None] = mapped_column(
        String(255), comment='来源文件名，仅用于知识管理，不参与向量化')
    questions: Mapped[str] = mapped_column(Text, comment='真实问法或章节标题，多个问法用换行分隔，参与向量化')
    answer: Mapped[str] = mapped_column(Text, comment='正文答案，参与向量化')
    section_path: Mapped[str | None] = mapped_column(String(512), comment='章节路径，用于溯源，不参与向量化')
    content_type: Mapped[str | None] = mapped_column(String(32), comment='知识类型，例如 faq、policy、manual')
    is_key_clause: Mapped[bool] = mapped_column(Boolean, server_default=false(), comment='是否为关键条款')
    prev_chunk_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("knowledge_chunks.id", name="fk_knowledge_chunks_prev", ondelete="SET NULL"), comment='前一个相邻 chunk 的主键')
    next_chunk_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("knowledge_chunks.id", name="fk_knowledge_chunks_next", ondelete="SET NULL"), comment='后一个相邻 chunk 的主键')
    vector_id: Mapped[str | None] = mapped_column(String(64), comment='Milvus knowledge 集合中的主键，写入成功后回填')
    vectorize_status: Mapped[str] = mapped_column(String(16), server_default="pending", comment='向量化状态：pending 待处理，done 已完成')
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), comment='创建时间')
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), comment='最后更新时间')


class QaExtractionStaging(Base):
    """历史对话抽取的候选问答，尚未筛选时不参与在线检索。"""

    __tablename__ = "qa_extraction_staging"
    __table_args__ = (
        CheckConstraint("status IN ('extracted', 'kept', 'discarded', 'approved', 'rejected')",
                        name="ck_qa_extraction_staging_status"),
        Index("idx_qa_extraction_staging_batch_no", "batch_no"),
        Index("idx_qa_extraction_staging_status", "status"),
        {"comment": "历史客服对话抽取问答的离线暂存表"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True, comment='暂存记录主键')
    batch_no: Mapped[str] = mapped_column(String(64), comment='对话知识抽取批次号')
    source_ref: Mapped[str | None] = mapped_column(String(255), comment='来源会话或导出文件标识')
    question: Mapped[str] = mapped_column(Text, comment='LLM 从历史对话中抽取的问题')
    answer: Mapped[str] = mapped_column(Text, comment='LLM 从历史对话中抽取的答案')
    status: Mapped[str] = mapped_column(String(16), server_default="extracted", comment='候选状态：extracted、kept、discarded、approved 或 rejected')
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), comment='抽取写入时间')


class LowConfidenceQuestion(Base):
    """检索证据不足的事件记录，供后续排查知识缺口或门槛误拒。"""

    __tablename__ = "low_confidence_questions"
    __table_args__ = (
        Index("idx_low_confidence_created_at", "created_at"),
        {"comment": "检索低置信度问题池"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), comment="来源会话")
    raw_question: Mapped[str] = mapped_column(Text, comment="用户原话")
    source: Mapped[str] = mapped_column(
        String(32), server_default="retrieval_low_conf", comment="入池入口")
    reason: Mapped[str] = mapped_column(Text, comment="无命中或分数低于门槛的原因")
    top_score: Mapped[float | None] = mapped_column(Double, comment="最高精排分，无命中为 NULL")
    threshold: Mapped[float] = mapped_column(Double, comment="当次实际门槛，由调用方显式记录")
    # 保存当时的原文与得分；无命中使用空列表，不随知识库更新而变化。
    retrieved_chunks: Mapped[list] = mapped_column(
        JSONB(none_as_null=True), server_default=text("'[]'::jsonb"), comment="当次召回证据快照")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), comment="入池时间")
