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
    Integer,
    String,
    Text,
    UniqueConstraint,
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
    summary: Mapped[str | None] = mapped_column(
        Text, comment="最近几段摘要拼接后的文本，供本轮模型输入使用")
    summary_upto_msg_id: Mapped[int | None] = mapped_column(
        BigInteger, comment="摘要覆盖的最后一条消息ID，此ID及之前的消息已进入摘要")
    layer1_from_msg_id: Mapped[int | None] = mapped_column(
        BigInteger, comment="最近层的前置边界，此ID之后保留原文，摘要边界之后至此ID为中间层")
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


class ConversationSummary(Base):
    """一批原始对话生成的一段摘要，保存后不重写。"""

    __tablename__ = "conversation_summaries"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uk_conv_seq"),
        Index("idx_conv_upto", "conversation_id", "upto_msg_id"),
        {"comment": "会话分段摘要，每段独立保存，不合并重写旧段"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), comment="所属会话")
    seq: Mapped[int] = mapped_column(comment="该会话的摘要段号，从1开始")
    from_msg_id: Mapped[int] = mapped_column(
        BigInteger, comment="本段覆盖的第一条消息ID，包含此消息")
    upto_msg_id: Mapped[int] = mapped_column(
        BigInteger, comment="本段覆盖的最后一条消息ID，包含此消息")
    content: Mapped[str] = mapped_column(Text, comment="本段摘要正文")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), comment="摘要创建时间")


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
    reply_context: Mapped[dict | None] = mapped_column(
        JSONB(none_as_null=True), comment="最终答复对应的用户消息编号和当轮召回快照")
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
        UniqueConstraint("conversation_id", "tool_call_id", name="uk_tickets_tool_call"),
    )

    # 工单编号
    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    # 关联会话
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), nullable=False
    )
    tool_call_id: Mapped[str | None] = mapped_column(String(64), comment="聊天建单调用编号；表单提交为空")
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


class ReviewQueue(Base):
    """归并后的知识缺口，一行对应一个审核项。"""

    __tablename__ = "review_queue"
    __table_args__ = (
        CheckConstraint("review_status IN ('待审', '通过', '驳回')", name="ck_review_queue_status"),
        Index("idx_review_queue_status", "review_status"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    normalized_question: Mapped[str] = mapped_column(String(512))
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text)
    occurrence_count: Mapped[int] = mapped_column(Integer, server_default="1")
    review_status: Mapped[str] = mapped_column(String(8), server_default="待审")
    approved_answer: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class EvalRun(Base):
    """一轮已完成的知识问答评估。"""

    __tablename__ = "eval_runs"
    __table_args__ = (
        CheckConstraint("triggered_by IN ('定时', '手动')", name="ck_eval_runs_triggered_by"),
        Index("idx_eval_runs_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    triggered_by: Mapped[str] = mapped_column(String(8), server_default="定时")
    dataset_size: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict[str, float]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class LowConfidenceQuestion(Base):
    """检索证据不足的事件记录，供后续排查知识缺口或门槛误拒。"""

    __tablename__ = "low_confidence_questions"
    __table_args__ = (
        Index("idx_low_confidence_created_at", "created_at"),
        Index("idx_low_confidence_matched_review_id", "matched_review_id"),
        UniqueConstraint("answer_message_id", name="uk_lcq_answer_message"),
        {"comment": "检索低置信度问题池"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), comment="来源会话")
    raw_question: Mapped[str] = mapped_column(Text, comment="用户原话")
    source: Mapped[str] = mapped_column(
        String(32), server_default="retrieval_low_conf", comment="入池入口")
    answer_message_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("messages.id", ondelete="SET NULL", name="fk_lcq_answer_message"),
        comment="用户点踩的答复编号，同一答复只记一次")
    reason: Mapped[str] = mapped_column(Text, comment="无命中或分数低于门槛的原因")
    top_score: Mapped[float | None] = mapped_column(Double, comment="最高精排分，无命中为 NULL")
    threshold: Mapped[float | None] = mapped_column(Double, comment="当次实际门槛，用户反馈为空")
    # 未检索或旧快照缺失用空值，已检索无可用证据用空列表。
    retrieved_chunks: Mapped[list | None] = mapped_column(
        JSONB(none_as_null=True), server_default=text("'[]'::jsonb"), comment="当次召回证据快照")
    matched_review_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("review_queue.id", ondelete="SET NULL", name="fk_lcq_review"),
        comment="原话归并到的审核项，空值表示尚未处理")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), comment="入池时间")


class ToolAuditLog(Base):
    """一次工具调用的最终结果，独立于会话和业务事务保存。"""

    __tablename__ = "tool_audit_logs"
    __table_args__ = (
        CheckConstraint("status IN ('成功', '失败', '超时', '校验拦下', '权限拒绝')", name="ck_tool_audit_status"),
        CheckConstraint("tool_source IN ('builtin', 'mcp')", name="ck_tool_audit_source"),
        CheckConstraint("retry_count >= 0", name="ck_tool_audit_retry_count"),
        CheckConstraint("duration_ms >= 0", name="ck_tool_audit_duration_ms"),
        Index("idx_tool_audit_conversation_id", "conversation_id"),
        Index("idx_tool_audit_tool_name", "tool_name"),
        Index("idx_tool_audit_status", "status"),
        {"comment": "工具调用审计留痕"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    # 不挂外键，业务记录不存在或回滚时仍可保存审计。
    conversation_id: Mapped[int | None] = mapped_column(BigInteger, comment="所属会话")
    tool_call_id: Mapped[str | None] = mapped_column(String(64), comment="模型工具调用编号")
    tool_name: Mapped[str] = mapped_column(String(128), comment="工具名")
    tool_source: Mapped[str | None] = mapped_column(String(16), comment="内置或MCP；未知工具为空")
    mcp_server: Mapped[str | None] = mapped_column(String(64), comment="MCP服务名")
    arguments: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), comment="调用参数")
    result_summary: Mapped[str | None] = mapped_column(Text, comment="返回结果摘要")
    status: Mapped[str] = mapped_column(String(16), comment="本次调用结局")
    error_message: Mapped[str | None] = mapped_column(String(512), comment="失败或拦截原因")
    retry_count: Mapped[int] = mapped_column(server_default="0", comment="实际重试次数")
    duration_ms: Mapped[int] = mapped_column(comment="校验及执行总耗时，不含审计写入")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), comment="记录时间")
