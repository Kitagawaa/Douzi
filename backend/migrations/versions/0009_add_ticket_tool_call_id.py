"""为聊天建单增加重复提交保护。"""

from alembic import op
import sqlalchemy as sa

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tickets", sa.Column("tool_call_id", sa.String(64), nullable=True,
                                      comment="聊天建单调用编号；表单提交为空"))
    op.create_unique_constraint("uk_tickets_tool_call", "tickets", ["conversation_id", "tool_call_id"])


def downgrade() -> None:
    op.drop_constraint("uk_tickets_tool_call", "tickets", type_="unique")
    op.drop_column("tickets", "tool_call_id")
