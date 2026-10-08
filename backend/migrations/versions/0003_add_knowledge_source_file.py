"""为知识块新增来源文件名和查询索引。

Revision ID: 0003
Revises: 0002
"""

from alembic import op
import sqlalchemy as sa


revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 旧记录保持 NULL，后续核对归属再回填，不根据分类猜测文件名。
    op.add_column("knowledge_chunks", sa.Column(
        "source_file", sa.String(255), nullable=True,
        comment="来源文件名，仅用于知识管理，不参与向量化",
    ))
    op.create_index("idx_knowledge_chunks_source_file", "knowledge_chunks", ["source_file"])


def downgrade() -> None:
    op.drop_index("idx_knowledge_chunks_source_file", table_name="knowledge_chunks")
    op.drop_column("knowledge_chunks", "source_file")
