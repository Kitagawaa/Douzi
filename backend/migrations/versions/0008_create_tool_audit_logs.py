"""新增工具调用审计表，不挂业务外键。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tool_audit_logs",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("conversation_id", sa.BigInteger(), nullable=True, comment="所属会话"),
        sa.Column("tool_call_id", sa.String(64), nullable=True, comment="模型工具调用编号"),
        sa.Column("tool_name", sa.String(128), nullable=False, comment="工具名"),
        sa.Column("tool_source", sa.String(16), nullable=True, comment="内置或MCP；未知工具为空"),
        sa.Column("mcp_server", sa.String(64), nullable=True, comment="MCP服务名"),
        sa.Column("arguments", postgresql.JSONB(none_as_null=True), nullable=True, comment="调用参数"),
        sa.Column("result_summary", sa.Text(), nullable=True, comment="返回结果摘要"),
        sa.Column("status", sa.String(16), nullable=False, comment="本次调用结局"),
        sa.Column("error_message", sa.String(512), nullable=True, comment="失败或拦截原因"),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0", comment="实际重试次数"),
        sa.Column("duration_ms", sa.Integer(), nullable=False, comment="校验及执行总耗时，不含审计写入"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now(), comment="记录时间"),
        sa.CheckConstraint("status IN ('成功', '失败', '超时', '校验拦下', '权限拒绝')", name="ck_tool_audit_status"),
        sa.CheckConstraint("tool_source IN ('builtin', 'mcp')", name="ck_tool_audit_source"),
        sa.CheckConstraint("retry_count >= 0", name="ck_tool_audit_retry_count"),
        sa.CheckConstraint("duration_ms >= 0", name="ck_tool_audit_duration_ms"),
        comment="工具调用审计留痕",
    )
    op.create_index("idx_tool_audit_conversation_id", "tool_audit_logs", ["conversation_id"])
    op.create_index("idx_tool_audit_tool_name", "tool_audit_logs", ["tool_name"])
    op.create_index("idx_tool_audit_status", "tool_audit_logs", ["status"])


def downgrade() -> None:
    op.drop_table("tool_audit_logs")
