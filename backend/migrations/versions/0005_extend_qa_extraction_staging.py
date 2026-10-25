"""扩展历史对话候选的人工审核状态，不新增指纹或唯一索引。"""

from alembic import op
import sqlalchemy as sa


revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_qa_extraction_staging_status"
OLD_STATUSES = "status IN ('extracted', 'kept', 'discarded')"
NEW_STATUSES = "status IN ('extracted', 'kept', 'discarded', 'approved', 'rejected')"
OLD_COMMENT = "候选状态：extracted、kept 或 discarded"
NEW_COMMENT = "候选状态：extracted、kept、discarded、approved 或 rejected"


def upgrade() -> None:
    op.drop_constraint(CONSTRAINT, "qa_extraction_staging", type_="check")
    op.create_check_constraint(CONSTRAINT, "qa_extraction_staging", NEW_STATUSES)
    op.alter_column("qa_extraction_staging", "status", comment=NEW_COMMENT)


def downgrade() -> None:
    # 在改约束之前拒绝有损降级，不能抹掉已经形成的人工审核结论。
    reviewed = op.get_bind().scalar(sa.text(
        "SELECT EXISTS (SELECT 1 FROM qa_extraction_staging WHERE status IN ('approved', 'rejected'))"
    ))
    if reviewed:
        raise ValueError("存在 approved / rejected 审核记录，无法无损降级，请先人工核对。")
    op.drop_constraint(CONSTRAINT, "qa_extraction_staging", type_="check")
    op.create_check_constraint(CONSTRAINT, "qa_extraction_staging", OLD_STATUSES)
    op.alter_column("qa_extraction_staging", "status", comment=OLD_COMMENT)
