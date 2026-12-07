"""新增检索低置信度问题池，仅建表，尚不接入聊天写入流程。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "low_confidence_questions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("conversation_id", sa.BigInteger(), sa.ForeignKey("conversations.id"), nullable=True,
                  comment="来源会话"),
        sa.Column("raw_question", sa.Text(), nullable=False, comment="用户原话"),
        sa.Column("source", sa.String(32), nullable=False, server_default="retrieval_low_conf",
                  comment="入池入口"),
        sa.Column("reason", sa.Text(), nullable=False, comment="无命中或分数低于门槛的原因"),
        sa.Column("top_score", sa.Double(), nullable=True, comment="最高精排分，无命中为 NULL"),
        sa.Column("threshold", sa.Double(), nullable=False, comment="当次实际门槛，由调用方显式记录"),
        sa.Column("retrieved_chunks", postgresql.JSONB(none_as_null=True), nullable=False,
                  server_default=sa.text("'[]'::jsonb"), comment="当次召回证据快照"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now(), comment="入池时间"),
        comment="检索低置信度问题池",
    )
    op.create_index("idx_low_confidence_created_at", "low_confidence_questions", ["created_at"])


def downgrade() -> None:
    op.drop_index("idx_low_confidence_created_at", table_name="low_confidence_questions")
    op.drop_table("low_confidence_questions")
