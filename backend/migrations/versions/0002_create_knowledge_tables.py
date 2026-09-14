"""创建知识库正式表和对话抽取暂存表

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-13

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# Alembic 用这些编号确定迁移执行顺序。
revision: str = "0002"
down_revision: Union[str, Sequence[str], None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """创建知识库相关表。"""
    op.create_table(
        "knowledge_chunks",
        sa.Column(
            "id",
            sa.BigInteger(),
            sa.Identity(always=False),
            nullable=False,
            comment="chunk 主键，与 Milvus 集合主键对齐",
        ),
        sa.Column(
            "category",
            sa.String(length=255),
            nullable=False,
            comment="分类或上级标题路径，参与向量化",
        ),
        sa.Column(
            "questions",
            sa.Text(),
            nullable=False,
            comment="真实问法或章节标题，多个问法用换行分隔，参与向量化",
        ),
        sa.Column(
            "answer",
            sa.Text(),
            nullable=False,
            comment="正文答案，参与向量化",
        ),
        sa.Column(
            "section_path",
            sa.String(length=512),
            nullable=True,
            comment="章节路径，用于溯源，不参与向量化",
        ),
        sa.Column(
            "content_type",
            sa.String(length=32),
            nullable=True,
            comment="知识类型，例如 faq、policy、manual",
        ),
        sa.Column(
            "is_key_clause",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
            comment="是否为关键条款",
        ),
        sa.Column(
            "prev_chunk_id",
            sa.BigInteger(),
            nullable=True,
            comment="前一个相邻 chunk 的主键",
        ),
        sa.Column(
            "next_chunk_id",
            sa.BigInteger(),
            nullable=True,
            comment="后一个相邻 chunk 的主键",
        ),
        sa.Column(
            "vector_id",
            sa.String(length=64),
            nullable=True,
            comment="Milvus knowledge 集合中的主键，写入成功后回填",
        ),
        sa.Column(
            "vectorize_status",
            sa.String(length=16),
            server_default="pending",
            nullable=False,
            comment="向量化状态：pending 待处理，done 已完成",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
            comment="创建时间",
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
            comment="最后更新时间",
        ),
        sa.CheckConstraint(
            "vectorize_status IN ('pending', 'done')",
            name="ck_knowledge_chunks_vectorize_status",
        ),
        sa.ForeignKeyConstraint(
            ["prev_chunk_id"],
            ["knowledge_chunks.id"],
            name="fk_knowledge_chunks_prev",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["next_chunk_id"],
            ["knowledge_chunks.id"],
            name="fk_knowledge_chunks_next",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        comment="知识库 chunk 原文权威源",
    )
    op.create_index(
        "idx_knowledge_chunks_category",
        "knowledge_chunks",
        ["category"],
        unique=False,
    )
    op.create_index(
        "idx_knowledge_chunks_vectorize_status",
        "knowledge_chunks",
        ["vectorize_status"],
        unique=False,
    )

    op.create_table(
        "qa_extraction_staging",
        sa.Column(
            "id",
            sa.BigInteger(),
            sa.Identity(always=False),
            nullable=False,
            comment="暂存记录主键",
        ),
        sa.Column(
            "batch_no",
            sa.String(length=64),
            nullable=False,
            comment="对话知识抽取批次号",
        ),
        sa.Column(
            "source_ref",
            sa.String(length=255),
            nullable=True,
            comment="来源会话或导出文件标识",
        ),
        sa.Column(
            "question",
            sa.Text(),
            nullable=False,
            comment="LLM 从历史对话中抽取的问题",
        ),
        sa.Column(
            "answer",
            sa.Text(),
            nullable=False,
            comment="LLM 从历史对话中抽取的答案",
        ),
        sa.Column(
            "status",
            sa.String(length=16),
            server_default="extracted",
            nullable=False,
            comment="候选状态：extracted、kept 或 discarded",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
            comment="抽取写入时间",
        ),
        sa.CheckConstraint(
            "status IN ('extracted', 'kept', 'discarded')",
            name="ck_qa_extraction_staging_status",
        ),
        sa.PrimaryKeyConstraint("id"),
        comment="历史客服对话抽取问答的离线暂存表",
    )
    op.create_index(
        "idx_qa_extraction_staging_batch_no",
        "qa_extraction_staging",
        ["batch_no"],
        unique=False,
    )
    op.create_index(
        "idx_qa_extraction_staging_status",
        "qa_extraction_staging",
        ["status"],
        unique=False,
    )


def downgrade() -> None:
    """删除知识库相关表。"""
    op.drop_index(
        "idx_qa_extraction_staging_status",
        table_name="qa_extraction_staging",
    )
    op.drop_index(
        "idx_qa_extraction_staging_batch_no",
        table_name="qa_extraction_staging",
    )
    op.drop_table("qa_extraction_staging")

    op.drop_index(
        "idx_knowledge_chunks_vectorize_status",
        table_name="knowledge_chunks",
    )
    op.drop_index(
        "idx_knowledge_chunks_category",
        table_name="knowledge_chunks",
    )
    op.drop_table("knowledge_chunks")

