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
        mc.search_hybrid(client, value, "问题", 3)
    client.hybrid_search.assert_not_called()


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        mc.search_hybrid(Mock(), vector(), "问题", 0)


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
    client.query.return_value = [{"count(*)": 1}]
    client.hybrid_search.side_effect = ConnectionError("Milvus 不可用")
    with pytest.raises(ConnectionError):
        mc.search_hybrid(client, vector(), "运费", 1)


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
    assert mc.search_hybrid(client, vector(), "运费", 1, collection=collection) == []
    rows = [
        {"id": 1, "vector": vector(), "question": "运费怎么算", "answer": "满99包邮",
         "section_path": "配送/运费", "category": "配送", "content_type": "policy"},
        {"id": 2, "vector": vector(1), "question": "退货期限", "answer": "七天"},
    ]
    mc.upsert_vectors(client, rows, collection)
    hits = mc.search_hybrid(client, vector(), "运费", 1, collection=collection)
    assert hits[0]["id"] == 1
    assert hits[0]["score"] > 0
    rows[0]["answer"] = "满199包邮"
    mc.upsert_vectors(client, rows, collection)
    assert mc.count(client, collection) == 2
    assert client.get(collection, ids=[1], output_fields=["answer"])[0]["answer"] == "满199包邮"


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


def test_upsert_adds_bm25_text_without_changing_original_case():
    client = Mock()
    mc.upsert_vectors(client, [{"id": 1, "vector": vector(), "category": "耳机",
                                "question": "BR100支持降噪吗", "answer": "支持"}])
    row = client.upsert.call_args.args[1][0]
    assert row["text"] == "耳机\nBR100支持降噪吗\n支持"
    assert row["question"] == "BR100支持降噪吗"
    assert "sparse" not in row


def test_combined_text_limit_rejects_whole_batch_before_upsert():
    client = Mock()
    with pytest.raises(ValueError, match="text"):
        mc.upsert_vectors(client, [
            {"id": 1, "vector": vector(), "question": "正常", "answer": "正常"},
            {"id": 2, "vector": vector(), "category": "分类", "question": "问题", "answer": "中" * 21845},
        ])
    client.upsert.assert_not_called()


@pytest.mark.live
def test_live_production_ingestion_supports_bm25_and_checks_schema(live_collection):
    from copy import deepcopy
    client, collection = live_collection
    mc.ensure_collection(client, collection)
    mc.ensure_collection(client, collection)
    mc.upsert_vectors(client, [
        {"id": 1, "vector": vector(), "category": "耳机", "question": "BR100支持什么", "answer": "降噪"},
        {"id": 2, "vector": vector(1), "category": "耳机", "question": "BR300支持什么", "answer": "降噪"},
    ], collection)
    for query in ["br100", "BR100", "Br100"]:
        hits = client.search(collection, data=[query], anns_field="sparse", limit=5,
                             search_params={"metric_type": "BM25"}, output_fields=["text"],
                             consistency_level="Strong", timeout=30)[0]
        assert [hit["id"] for hit in hits] == [1]
        assert hits[0]["entity"]["text"] == "耳机\nBR100支持什么\n降噪"
    assert mc.search_hybrid(client, vector(), "运费", 1, collection=collection)[0]["id"] == 1
    description = client.describe_collection(collection)
    for defect in ("analyzer", "function", "sparse_index"):
        bad = deepcopy(description)
        proxy = Mock(wraps=client)
        if defect == "analyzer":
            next(f for f in bad["fields"] if f["name"] == "text")["params"]["analyzer_params"] = '{"type":"chinese"}'
        elif defect == "function":
            bad["functions"] = []
        else:
            proxy.list_indexes.return_value = ["vector"]
        proxy.describe_collection.return_value = bad
        with pytest.raises(ValueError):
            mc.ensure_collection(proxy, collection)
        proxy.drop_collection.assert_not_called()
    mc.delete_vector(client, 1, collection)
    assert client.search(collection, data=["br100"], anns_field="sparse", limit=5,
                         search_params={"metric_type": "BM25"}, consistency_level="Strong")[0] == []
