"""为最终答复保存召回快照，支持按答复记录用户反馈。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("messages", sa.Column(
        "reply_context", postgresql.JSONB(none_as_null=True), nullable=True,
        comment="最终答复对应的用户消息编号和当轮召回快照",
    ))
    op.add_column("low_confidence_questions", sa.Column(
        "answer_message_id", sa.BigInteger(), nullable=True,
        comment="用户点踩的答复编号，同一答复只记一次",
    ))
    op.create_foreign_key(
        "fk_lcq_answer_message", "low_confidence_questions", "messages",
        ["answer_message_id"], ["id"], ondelete="SET NULL",
    )
    op.create_unique_constraint("uk_lcq_answer_message", "low_confidence_questions", ["answer_message_id"])
    op.alter_column(
        "low_confidence_questions", "threshold", existing_type=sa.Double(), nullable=True,
        comment="当次实际门槛，用户反馈为空", existing_comment="当次实际门槛，由调用方显式记录",
    )
    op.alter_column("low_confidence_questions", "retrieved_chunks", existing_type=postgresql.JSONB(), nullable=True)


def downgrade() -> None:
    # 旧表要求这两列有值，将反馈中的空值转换为旧表可保存的占位值。
    op.execute("UPDATE low_confidence_questions SET threshold = 0 WHERE threshold IS NULL")
    op.execute("UPDATE low_confidence_questions SET retrieved_chunks = '[]'::jsonb WHERE retrieved_chunks IS NULL")
    op.alter_column(
        "low_confidence_questions", "threshold", existing_type=sa.Double(), nullable=False,
        comment="当次实际门槛，由调用方显式记录", existing_comment="当次实际门槛，用户反馈为空",
    )
    op.alter_column("low_confidence_questions", "retrieved_chunks", existing_type=postgresql.JSONB(), nullable=False)
    op.drop_constraint("uk_lcq_answer_message", "low_confidence_questions", type_="unique")
    op.drop_constraint("fk_lcq_answer_message", "low_confidence_questions", type_="foreignkey")
    op.drop_column("low_confidence_questions", "answer_message_id")
    op.drop_column("messages", "reply_context")
