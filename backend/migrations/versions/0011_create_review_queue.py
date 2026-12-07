"""新增归并后的待审队列，记录每条用户原话的归并去向。"""

from alembic import op
import sqlalchemy as sa


revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "review_queue",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("normalized_question", sa.String(512), nullable=False),
        sa.Column("ai_suggested_answer", sa.Text(), nullable=True),
        sa.Column("occurrence_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("review_status", sa.String(8), nullable=False, server_default="待审"),
        sa.Column("approved_answer", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("review_status IN ('待审', '通过', '驳回')", name="ck_review_queue_status"),
    )
    op.create_index("idx_review_queue_status", "review_queue", ["review_status"])
    op.add_column("low_confidence_questions", sa.Column(
        "matched_review_id", sa.BigInteger(), nullable=True, comment="原话归并到的审核项，空值表示尚未处理",
    ))
    op.create_foreign_key(
        "fk_lcq_review", "low_confidence_questions", "review_queue",
        ["matched_review_id"], ["id"], ondelete="SET NULL",
    )
    op.create_index("idx_low_confidence_matched_review_id", "low_confidence_questions", ["matched_review_id"])


def downgrade() -> None:
    op.drop_index("idx_low_confidence_matched_review_id", table_name="low_confidence_questions")
    op.drop_constraint("fk_lcq_review", "low_confidence_questions", type_="foreignkey")
    op.drop_column("low_confidence_questions", "matched_review_id")
    op.drop_table("review_queue")
