"""增加会话分层边界和分段摘要存储。"""

from alembic import op
import sqlalchemy as sa


revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column(
        "summary", sa.Text(), nullable=True,
        comment="最近几段摘要拼接后的文本，供本轮模型输入使用",
    ))
    op.add_column("conversations", sa.Column(
        "summary_upto_msg_id", sa.BigInteger(), nullable=True,
        comment="摘要覆盖的最后一条消息ID，此ID及之前的消息已进入摘要",
    ))
    op.add_column("conversations", sa.Column(
        "layer1_from_msg_id", sa.BigInteger(), nullable=True,
        comment="最近层的前置边界，此ID之后保留原文，摘要边界之后至此ID为中间层",
    ))

    op.create_table(
        "conversation_summaries",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("conversation_id", sa.BigInteger(), sa.ForeignKey("conversations.id"),
                  nullable=False, comment="所属会话"),
        sa.Column("seq", sa.Integer(), nullable=False, comment="该会话的摘要段号，从1开始"),
        sa.Column("from_msg_id", sa.BigInteger(), nullable=False,
                  comment="本段覆盖的第一条消息ID，包含此消息"),
        sa.Column("upto_msg_id", sa.BigInteger(), nullable=False,
                  comment="本段覆盖的最后一条消息ID，包含此消息"),
        sa.Column("content", sa.Text(), nullable=False, comment="本段摘要正文"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now(), comment="摘要创建时间"),
        sa.UniqueConstraint("conversation_id", "seq", name="uk_conv_seq"),
        comment="会话分段摘要，每段独立保存，不合并重写旧段",
    )
    op.create_index("idx_conv_upto", "conversation_summaries", ["conversation_id", "upto_msg_id"])


def downgrade() -> None:
    op.drop_index("idx_conv_upto", table_name="conversation_summaries")
    op.drop_table("conversation_summaries")
    op.drop_column("conversations", "layer1_from_msg_id")
    op.drop_column("conversations", "summary_upto_msg_id")
    op.drop_column("conversations", "summary")
