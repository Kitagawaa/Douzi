from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from app.api import kb
from app.db import knowledge_repository
from app.knowledge_base import milvus_client, vector_store_status
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_collection_status_reads_existing_count_without_creating():
    client = Mock()
    client.has_collection.return_value = True
    client.query.return_value = [{"count(*)": 7}]
    assert milvus_client.collection_status(client) == (True, 7)
    client.create_collection.assert_not_called()


def test_collection_status_skips_count_when_collection_missing():
    client = Mock()
    client.has_collection.return_value = False
    assert milvus_client.collection_status(client) == (False, 0)
    client.query.assert_not_called()


@pytest.mark.anyio
async def test_vector_status_compares_counts_without_claiming_full_consistency(monkeypatch):
    monkeypatch.setattr(knowledge_repository, "knowledge_status", AsyncMock(return_value={"total": 9, "pending": 2, "done": 7}))
    monkeypatch.setattr(vector_store_status, "_read_collection_status", lambda: (True, 6))
    result = await vector_store_status.get_status()
    assert result == {
        "collection": "knowledge", "exists": True, "vector_count": 6,
        "done": 7, "pending": 2, "difference": -1, "counts_match": False,
    }


@pytest.mark.anyio
async def test_missing_collection_is_not_reported_as_matching(monkeypatch):
    monkeypatch.setattr(knowledge_repository, "knowledge_status", AsyncMock(return_value={"total": 0, "pending": 0, "done": 0}))
    monkeypatch.setattr(vector_store_status, "_read_collection_status", lambda: (False, 0))
    result = await vector_store_status.get_status()
    assert result["exists"] is False
    assert result["counts_match"] is False


def test_vector_status_api_returns_summary_and_hides_service_errors(monkeypatch):
    status = {"collection": "knowledge", "exists": True, "vector_count": 7,
              "done": 7, "pending": 0, "difference": 0, "counts_match": True}
    monkeypatch.setattr(kb.vector_store_status, "get_status", AsyncMock(return_value=status))
    client = TestClient(app)
    assert client.get("/api/kb/vector-status").json() == status

    monkeypatch.setattr(kb.vector_store_status, "get_status", AsyncMock(side_effect=ConnectionError("private address")))
    response = client.get("/api/kb/vector-status")
    assert response.status_code == 502
    assert "private" not in response.text


def test_vector_ids_reads_all_batches_and_closes_iterator():
    client = Mock()
    client.has_collection.return_value = True
    iterator = client.query_iterator.return_value
    iterator.next.side_effect = [[{"id": 3}, {"id": 1}], [{"id": 3}, {"id": 2}], []]
    assert milvus_client.list_vector_ids(client) == (True, {1, 2, 3})
    assert client.query_iterator.call_args.kwargs["output_fields"] == ["id"]
    iterator.close.assert_called_once()


def test_vector_ids_missing_collection_and_failed_scan():
    client = Mock()
    client.has_collection.return_value = False
    assert milvus_client.list_vector_ids(client) == (False, set())
    client.query_iterator.assert_not_called()
    client.has_collection.return_value = True
    iterator = client.query_iterator.return_value
    iterator.next.side_effect = ConnectionError("scan failed")
    with pytest.raises(ConnectionError):
        milvus_client.list_vector_ids(client)
    iterator.close.assert_called_once()


@pytest.mark.anyio
async def test_audit_detects_different_ids_even_when_counts_equal(monkeypatch):
    monkeypatch.setattr(knowledge_repository, "list_vectorized_chunk_ids", AsyncMock(return_value={1, 2, 3}), raising=False)
    monkeypatch.setattr(vector_store_status, "_read_vector_ids", lambda: (True, {1, 2, 4}), raising=False)
    result = await vector_store_status.audit_ids()
    assert result == {
        "collection": "knowledge", "exists": True, "done": 3, "vector_count": 3,
        "missing_count": 1, "orphan_count": 1, "missing_ids": [3], "orphan_ids": [4],
    }


@pytest.mark.anyio
async def test_audit_reports_all_missing_when_collection_absent(monkeypatch):
    monkeypatch.setattr(knowledge_repository, "list_vectorized_chunk_ids", AsyncMock(return_value={1, 2}), raising=False)
    monkeypatch.setattr(vector_store_status, "_read_vector_ids", lambda: (False, set()), raising=False)
    result = await vector_store_status.audit_ids()
    assert result["exists"] is False
    assert result["missing_ids"] == [1, 2]
    assert result["orphan_count"] == 0


@pytest.mark.anyio
async def test_audit_limits_samples_but_keeps_total_counts(monkeypatch):
    monkeypatch.setattr(knowledge_repository, "list_vectorized_chunk_ids", AsyncMock(return_value=set(range(1, 31))), raising=False)
    monkeypatch.setattr(vector_store_status, "_read_vector_ids", lambda: (True, set(range(31, 61))), raising=False)
    result = await vector_store_status.audit_ids()
    assert result["missing_count"] == result["orphan_count"] == 30
    assert result["missing_ids"] == list(range(1, 21))
    assert result["orphan_ids"] == list(range(31, 51))


def test_audit_api_returns_result_and_hides_failure(monkeypatch):
    result = {"collection": "knowledge", "exists": True, "done": 1, "vector_count": 1,
              "missing_count": 0, "orphan_count": 0, "missing_ids": [], "orphan_ids": []}
    monkeypatch.setattr(vector_store_status, "audit_ids", AsyncMock(return_value=result), raising=False)
    client = TestClient(app)
    response = client.get("/api/kb/vector-audit")
    assert response.status_code == 200
    assert response.json() == result
    monkeypatch.setattr(vector_store_status, "audit_ids", AsyncMock(side_effect=ConnectionError("private address")))
    response = client.get("/api/kb/vector-audit")
    assert response.status_code == 502
    assert "private" not in response.text
