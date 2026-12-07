from importlib import import_module
from uuid import uuid4

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.common.config import settings


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_migration_extends_states_without_changing_rows_or_adding_fields():
    migration = import_module("migrations.versions.0005_extend_qa_extraction_staging")
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            schema = f"test_mining_migration_{uuid4().hex}"
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            old = import_module("migrations.versions.0002_create_knowledge_tables")

            def apply(sync_connection, function):
                with Operations.context(MigrationContext.configure(sync_connection)):
                    function()

            await connection.run_sync(apply, old.upgrade)
            for state in ("extracted", "kept", "discarded"):
                await connection.execute(text("INSERT INTO qa_extraction_staging "
                    "(batch_no, source_ref, question, answer, status) VALUES ('old', 'conv:1', '问题', '答案', :state)"), {"state": state})
            before = (await connection.execute(text("SELECT * FROM qa_extraction_staging ORDER BY id"))).all()
            await connection.run_sync(apply, migration.upgrade)
            assert (await connection.execute(text("SELECT * FROM qa_extraction_staging ORDER BY id"))).all() == before
            columns = list((await connection.execute(text("SELECT * FROM qa_extraction_staging LIMIT 0"))).keys())
            assert "fingerprint" not in columns
            assert not await connection.scalar(text("SELECT count(*) FROM pg_indexes WHERE schemaname=:schema "
                "AND tablename='qa_extraction_staging' AND indexdef LIKE 'CREATE UNIQUE%' AND indexname NOT LIKE '%pkey'"), {"schema": schema})
            for state in ("approved", "rejected"):
                await connection.execute(text("UPDATE qa_extraction_staging SET status=:state WHERE id=1"), {"state": state})
                with pytest.raises(ValueError, match="approved|rejected|审核"):
                    await connection.run_sync(apply, migration.downgrade)
                assert await connection.scalar(text("SELECT status FROM qa_extraction_staging WHERE id=1")) == state
            await connection.execute(text("UPDATE qa_extraction_staging SET status='extracted' WHERE id=1"))
            await connection.run_sync(apply, migration.downgrade)
            assert (await connection.execute(text("SELECT * FROM qa_extraction_staging ORDER BY id"))).all() == before
            # 降级确实恢复旧约束，而非只修改版本号。
            with pytest.raises(Exception, match="ck_qa_extraction_staging_status"):
                async with connection.begin_nested():
                    await connection.execute(text("UPDATE qa_extraction_staging SET status='approved' WHERE id=1"))
            await transaction.rollback()
    finally:
        await engine.dispose()
