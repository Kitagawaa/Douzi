import importlib
from uuid import uuid4

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.common.config import settings
from app.knowledge_base.documents import chunk_fingerprint


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("duplicate", [False, True])
async def test_migration_preserves_rows_and_rejects_duplicates(duplicate):
    migration = importlib.import_module("migrations.versions.0004_add_knowledge_fingerprint")
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            schema = f"test_migration_{uuid4().hex}"
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            await connection.execute(text("CREATE TABLE knowledge_chunks (id bigint PRIMARY KEY, "
                                          "source_file varchar(255), category text, questions text, answer text, "
                                          "vectorize_status text, vector_id text, prev_chunk_id bigint, next_chunk_id bigint)"))
            await connection.execute(text("INSERT INTO knowledge_chunks VALUES "
                                          "(10, '运费.md', '配送', '运费', '1.5 元', 'done', '10', NULL, NULL)"))
            if duplicate:
                await connection.execute(text("INSERT INTO knowledge_chunks SELECT 11, source_file, category, questions, "
                                              "answer, vectorize_status, '11', NULL, NULL FROM knowledge_chunks WHERE id=10"))

            def upgrade(sync_connection):
                with Operations.context(MigrationContext.configure(sync_connection)):
                    migration.upgrade()

            if duplicate:
                with pytest.raises(ValueError, match="运费.md"):
                    await connection.run_sync(upgrade)
                assert await connection.scalar(text("SELECT count(*) FROM knowledge_chunks")) == 2
            else:
                await connection.run_sync(upgrade)
                row = (await connection.execute(text("SELECT * FROM knowledge_chunks"))).mappings().one()
                assert row["fingerprint"] == chunk_fingerprint("配送", "运费", "1.5 元")
                assert (row["id"], row["answer"], row["vector_id"], row["vectorize_status"], row["prev_chunk_id"], row["next_chunk_id"]) == (10, "1.5 元", "10", "done", None, None)
                indexes = await connection.scalar(text("SELECT count(*) FROM pg_indexes WHERE schemaname=:schema "
                                                       "AND indexname='uq_knowledge_chunks_source_file_fingerprint'"), {"schema": schema})
                assert indexes == 1
                def downgrade(sync_connection):
                    with Operations.context(MigrationContext.configure(sync_connection)):
                        migration.downgrade()
                await connection.run_sync(downgrade)
                assert await connection.scalar(text("SELECT count(*) FROM knowledge_chunks")) == 1
            await transaction.rollback()
    finally:
        await engine.dispose()
