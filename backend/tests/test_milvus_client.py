from unittest.mock import Mock
from uuid import uuid4

import pytest
from pymilvus import DataType

from app.knowledge_base import milvus_client as mc


def vector(axis=0):
    values = [0.0] * mc.DIM
    values[axis] = 1.0
    return values


def test_empty_write_does_not_call_server():
    client = Mock()
    mc.upsert_vectors(client, [])
    client.upsert.assert_not_called()


@pytest.mark.parametrize("value", [[1.0], [float("nan")] * 1024, [0.0] * 1024])
def test_invalid_search_vector_is_rejected(value):
    client = Mock()
    with pytest.raises(ValueError):
        mc.search(client, value, 3)
    client.search.assert_not_called()


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        mc.search(Mock(), vector(), 0)


def test_invalid_write_batch_is_rejected_before_request():
    client = Mock()
    with pytest.raises(ValueError):
        mc.upsert_vectors(client, [
            {"id": 1, "vector": vector(), "question": "运费", "answer": "包邮"},
            {"id": 2, "vector": [1.0], "question": "退货", "answer": "七天"},
        ])
    client.upsert.assert_not_called()


def test_text_limit_counts_utf8_bytes():
    client = Mock()
    with pytest.raises(ValueError, match="question"):
        mc.upsert_vectors(client, [{
            "id": 1, "vector": vector(), "question": "中" * 3000, "answer": "说明",
        }])
    client.upsert.assert_not_called()


def test_connection_failure_is_not_reported_as_no_hits():
    client = Mock()
    client.search.side_effect = ConnectionError("Milvus 不可用")
    with pytest.raises(ConnectionError):
        mc.search(client, vector(), 1)


@pytest.fixture
def live_collection():
    client = mc.get_client()
    collection = f"test_douzi_{uuid4().hex}"
    try:
        yield client, collection
    finally:
        if client.has_collection(collection, timeout=30):
            client.drop_collection(collection, timeout=30)
        client.close()


@pytest.mark.live
def test_live_create_search_and_idempotent_upsert(live_collection):
    client, collection = live_collection
    mc.ensure_collection(client, collection)
    mc.ensure_collection(client, collection)
    assert mc.count(client, collection) == 0
    assert mc.search(client, vector(), 1, collection) == []
    rows = [
        {"id": 1, "vector": vector(), "question": "运费怎么算", "answer": "满99包邮",
         "section_path": "配送/运费", "category": "配送", "content_type": "policy"},
        {"id": 2, "vector": vector(1), "question": "退货期限", "answer": "七天"},
    ]
    mc.upsert_vectors(client, rows, collection)
    hits = mc.search(client, vector(), 1, collection)
    assert hits[0]["id"] == 1
    assert hits[0]["score"] == pytest.approx(1.0)
    assert hits[0]["question"] == "运费怎么算"
    assert hits[0]["section_path"] == "配送/运费"
    rows[0]["answer"] = "满199包邮"
    mc.upsert_vectors(client, rows, collection)
    assert mc.count(client, collection) == 2
    assert mc.search(client, vector(), 1, collection)[0]["answer"] == "满199包邮"


@pytest.mark.live
def test_live_incompatible_collection_is_not_replaced(live_collection):
    client, collection = live_collection
    client.create_collection(collection, dimension=3, metric_type="COSINE", timeout=30)
    with pytest.raises(ValueError, match="结构"):
        mc.ensure_collection(client, collection)
    fields = client.describe_collection(collection)["fields"]
    field = next(field for field in fields if field["type"] == DataType.FLOAT_VECTOR)
    assert int(field["params"]["dim"]) == 3


def test_delete_vector_uses_postgres_id_and_skips_missing_collection():
    client = Mock()
    client.has_collection.return_value = True
    mc.delete_vector(client, 42)
    client.delete.assert_called_once_with(mc.COLLECTION, ids=[42], timeout=mc.TIMEOUT)
    client.has_collection.return_value = False
    client.delete.reset_mock()
    mc.delete_vector(client, 42)
    client.delete.assert_not_called()


def test_delete_vectors_batched_and_missing_collection():
    client = Mock()
    client.has_collection.return_value = True
    mc.delete_vectors(client, [1, 2, 3], batch_size=2)
    assert [call.kwargs["ids"] for call in client.delete.call_args_list] == [[1, 2], [3]]
    client.delete.reset_mock()
    client.has_collection.return_value = False
    mc.delete_vectors(client, [1, 2, 3])
    client.delete.assert_not_called()
