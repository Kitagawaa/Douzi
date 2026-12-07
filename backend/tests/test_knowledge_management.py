from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.db import knowledge_repository
from app.knowledge_base import management, milvus_client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_delete_chunk_deletes_vector_before_postgres(monkeypatch):
    steps = []
    async def get_chunk(chunk_id, source_file):
        assert (chunk_id, source_file) == (8, "售后政策")
        return SimpleNamespace(id=8)
    async def delete_chunk(chunk_id, source_file):
        steps.append("postgres")
        return True
    client = Mock()
    monkeypatch.setattr(knowledge_repository, "get_knowledge_chunk", get_chunk, raising=False)
    monkeypatch.setattr(knowledge_repository, "delete_knowledge_chunk", delete_chunk, raising=False)
    monkeypatch.setattr(milvus_client, "get_client", lambda: client)
    monkeypatch.setattr(milvus_client, "delete_vector", lambda c, chunk_id: steps.append("milvus"), raising=False)
    await management.delete_knowledge_chunk("售后政策", 8)
    assert steps == ["milvus", "postgres"]
    client.close.assert_called_once()


@pytest.mark.anyio
async def test_vector_failure_keeps_postgres_chunk(monkeypatch):
    async def get_chunk(chunk_id, source_file):
        return SimpleNamespace(id=chunk_id)
    async def should_not_delete(*args):
        pytest.fail("Milvus 失败后不得删除 PostgreSQL 块")
    client = Mock()
    monkeypatch.setattr(knowledge_repository, "get_knowledge_chunk", get_chunk, raising=False)
    monkeypatch.setattr(knowledge_repository, "delete_knowledge_chunk", should_not_delete, raising=False)
    monkeypatch.setattr(milvus_client, "get_client", lambda: client)
    def fail(*args):
        raise ConnectionError("Milvus 离线")
    monkeypatch.setattr(milvus_client, "delete_vector", fail, raising=False)
    with pytest.raises(ConnectionError):
        await management.delete_knowledge_chunk("售后政策", 8)
    client.close.assert_called_once()


@pytest.mark.anyio
async def test_missing_chunk_does_not_access_milvus(monkeypatch):
    async def get_chunk(*args):
        return None
    monkeypatch.setattr(knowledge_repository, "get_knowledge_chunk", get_chunk, raising=False)
    monkeypatch.setattr(milvus_client, "get_client", lambda: pytest.fail("不应连接 Milvus"))
    with pytest.raises(FileNotFoundError):
        await management.delete_knowledge_chunk("售后政策", 8)


@pytest.mark.anyio
async def test_delete_file_vectors_before_postgres(monkeypatch):
    steps = []
    async def ids(source_file):
        assert source_file == "售后政策"
        return [8, 9]
    async def delete_file(source_file):
        steps.append("postgres")
        return 2
    client = Mock()
    monkeypatch.setattr(knowledge_repository, "list_file_chunk_ids", ids, raising=False)
    monkeypatch.setattr(knowledge_repository, "delete_file_chunks", delete_file, raising=False)
    monkeypatch.setattr(milvus_client, "get_client", lambda: client)
    monkeypatch.setattr(milvus_client, "delete_vectors", lambda c, row_ids: steps.append(("milvus", row_ids)), raising=False)
    await management.delete_knowledge_file("售后政策")
    assert steps == [("milvus", [8, 9]), "postgres"]
    client.close.assert_called_once()


@pytest.mark.anyio
async def test_delete_file_vector_failure_preserves_postgres(monkeypatch):
    async def ids(*args):
        return [8, 9]
    async def should_not_delete(*args):
        pytest.fail("向量删除失败时不应删除原文")
    client = Mock()
    monkeypatch.setattr(knowledge_repository, "list_file_chunk_ids", ids, raising=False)
    monkeypatch.setattr(knowledge_repository, "delete_file_chunks", should_not_delete, raising=False)
    monkeypatch.setattr(milvus_client, "get_client", lambda: client)
    def fail(*args):
        raise ConnectionError("Milvus 离线")
    monkeypatch.setattr(milvus_client, "delete_vectors", fail, raising=False)
    with pytest.raises(ConnectionError):
        await management.delete_knowledge_file("售后政策")
    client.close.assert_called_once()


@pytest.mark.anyio
async def test_missing_file_does_not_access_milvus(monkeypatch):
    async def ids(*args):
        return []
    monkeypatch.setattr(knowledge_repository, "list_file_chunk_ids", ids, raising=False)
    monkeypatch.setattr(milvus_client, "get_client", lambda: pytest.fail("不应连接 Milvus"))
    with pytest.raises(FileNotFoundError):
        await management.delete_knowledge_file("不存在")
