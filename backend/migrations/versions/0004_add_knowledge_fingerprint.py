"""回填切块指纹并约束同一文件内的重复内容。"""

import hashlib
import json

from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("knowledge_chunks", sa.Column("fingerprint", sa.String(64), nullable=True,
                                              comment="切块内容指纹，仅用于入库查重"))
    connection = op.get_bind()
    last_id = 0
    while True:
        rows = connection.execute(sa.text(
            "SELECT id, category, questions, answer FROM knowledge_chunks "
            "WHERE id > :last_id ORDER BY id LIMIT 500"
        ), {"last_id": last_id}).mappings().all()
        if not rows:
            break
        updates = []
        for row in rows:
            content = json.dumps([row["category"], row["questions"], row["answer"]],
                                 ensure_ascii=False, separators=(",", ":"))
            updates.append({"id": row["id"], "fingerprint": hashlib.sha256(content.encode("utf-8")).hexdigest()})
        connection.execute(sa.text("UPDATE knowledge_chunks SET fingerprint = :fingerprint WHERE id = :id"), updates)
        last_id = rows[-1]["id"]
    duplicates = connection.execute(sa.text(
        "SELECT source_file, array_agg(id ORDER BY id) AS ids FROM knowledge_chunks "
        "WHERE source_file IS NOT NULL GROUP BY source_file, fingerprint HAVING count(*) > 1 LIMIT 20"
    )).all()
    if duplicates:
        raise ValueError(f"已有知识块重复，请先核对来源和 ID；未自动删除数据：{duplicates}")
    op.create_index("uq_knowledge_chunks_source_file_fingerprint", "knowledge_chunks",
                    ["source_file", "fingerprint"], unique=True)
    op.alter_column("knowledge_chunks", "fingerprint", nullable=False)


def downgrade() -> None:
    op.drop_index("uq_knowledge_chunks_source_file_fingerprint", table_name="knowledge_chunks")
    op.drop_column("knowledge_chunks", "fingerprint")
