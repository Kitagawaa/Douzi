"""临时集合验证；RUN_MILVUS_BM25=1 python -m pytest 本文件 -v -s。

只操作随机 test_bm25_ 集合，不调用 Embedding，不修改正式 knowledge。
"""
import os
from uuid import uuid4

import pytest
from pymilvus import DataType, Function, FunctionType, MilvusClient

ANALYZER = {"tokenizer": "jieba", "filter": ["lowercase"]}

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_MILVUS_BM25") != "1", reason="需显式启用真实 BM25 验证"),
]


def vector(axis=0):
    result = [0.0] * 1024
    result[axis] = 1.0
    return result


@pytest.fixture
def collection():
    client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"), timeout=30)
    name = f"test_bm25_{uuid4().hex}"
    try:
        print(f"server={client.get_server_version()}, collection={name}")
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("text", DataType.VARCHAR, max_length=65535,
                         enable_analyzer=True, analyzer_params=ANALYZER)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(name="text_to_bm25", function_type=FunctionType.BM25,
                                     input_field_names=["text"], output_field_names=["sparse"]))
        indexes = client.prepare_index_params()
        indexes.add_index("vector", index_type="AUTOINDEX", metric_type="COSINE")
        indexes.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client.create_collection(name, schema=schema, index_params=indexes,
                                 consistency_level="Strong", timeout=30)
        client.load_collection(name, timeout=30)
        yield client, name
    finally:
        try:
            if client.has_collection(name, timeout=30):
                client.drop_collection(name, timeout=30)
            assert not client.has_collection(name, timeout=30)
            print(f"cleaned={name}")
        finally:
            client.close()


def search(client, name, query):
    return client.search(name, data=[query], anns_field="sparse", limit=10,
                         search_params={"metric_type": "BM25"}, output_fields=["text"],
                         consistency_level="Strong", timeout=30)[0]


def test_chinese_analyzer_preserves_model_tokens(collection):
    client, _ = collection
    for text, expected in [("BR100耳机支持降噪", "br100"), ("br100耳机", "br100"),
                           ("BR300耳机", "br300")]:
        tokens = client.run_analyzer(texts=text, analyzer_params=ANALYZER, timeout=30)
        print(f"analyzer {text!r}: {tokens}")
        assert expected in tokens.tokens
    tokens = client.run_analyzer(texts="BR-100耳机", analyzer_params=ANALYZER, timeout=30)
    print("hyphen:", tokens)
    assert "br-100" in tokens.tokens


def test_model_bm25_and_dense_search(collection):
    client, name = collection
    client.upsert(name, [
        {"id": 1, "text": "BR100耳机支持主动降噪", "vector": vector(0)},
        {"id": 2, "text": "br300耳机支持主动降噪", "vector": vector(1)},
        {"id": 3, "text": "Br400耳机支持主动降噪", "vector": vector(2)},
    ], timeout=30)
    for query, expected in [(case, expected)
                            for model, expected in [("br100", 1), ("br300", 2), ("br400", 3)]
                            for case in (model.lower(), model.upper(), model.capitalize())]:
        hits = search(client, name, query)
        assert hits and hits[0]["id"] == expected
        assert {hit["id"] for hit in hits} == {expected}
    assert search(client, name, "br100")[0]["entity"]["text"] == "BR100耳机支持主动降噪"
    assert search(client, name, "BR999") == []
    assert len(search(client, name, "降噪")) == 3
    hits = client.search(name, data=[vector(1)], anns_field="vector", limit=1,
                         search_params={"metric_type": "COSINE"}, timeout=30)
    assert hits[0][0]["id"] == 2
    assert hits[0][0]["distance"] == pytest.approx(1.0)


def test_upsert_refreshes_bm25_and_delete_removes_both_vectors(collection):
    client, name = collection
    row = {"id": 1, "text": "BR100支持降噪", "vector": vector()}
    client.upsert(name, [row], timeout=30)
    assert search(client, name, "BR100")[0]["id"] == 1
    row["text"] = "ZX900支持防水"
    client.upsert(name, [row], timeout=30)
    assert client.query(name, filter="", output_fields=["count(*)"], timeout=30)[0]["count(*)"] == 1
    assert search(client, name, "BR100") == []
    assert search(client, name, "ZX900")[0]["id"] == 1
    client.delete(name, ids=[1], timeout=30)
    assert search(client, name, "ZX900") == []
    assert client.search(name, data=[vector()], anns_field="vector", limit=1,
                         search_params={"metric_type": "COSINE"}, timeout=30)[0] == []


def test_hyphenated_model_remains_distinct(collection):
    client, name = collection
    client.upsert(name, [
        {"id": 1, "text": "BR-100耳机", "vector": vector()},
        {"id": 2, "text": "BR100耳机", "vector": vector(1)},
    ], timeout=30)
    for query in ("BR-100", "br-100", "Br-100"):
        assert {hit["id"] for hit in search(client, name, query)} == {1}
    assert {hit["id"] for hit in search(client, name, "br100")} == {2}


def test_hybrid_uses_both_rankings(collection):
    from app.knowledge_base import milvus_client as mc
    client, name = collection
    client.upsert(name, [
        {'id': 1, 'text': 'BR300', 'vector': vector(0)},
        {'id': 2, 'text': 'BR100', 'vector': [0.8, 0.6] + [0.0] * 1022},
        {'id': 3, 'text': 'BR400', 'vector': vector(1)},
    ])
    assert [h['id'] for h in mc.search_single(client, vector(0), 3, field='vector', collection=name)] == [1, 2, 3]
    assert [h['id'] for h in mc.search_single(client, 'br100', 3, field='sparse', collection=name)] == [2]
    # dense 排名 1、2、3，BM25 仅命中 2；融合后 2 超过 dense 第一名。
    for query in ('BR100', 'br100', 'Br100'):
        assert [h['id'] for h in search(client, name, query)] == [2]
        hits = mc.search_hybrid(client, vector(0), query, 3, recall_k=3, collection=name)
        assert [h['id'] for h in hits] == [2, 1, 3]
        assert len({h['id'] for h in hits}) == 3
        assert [h['score'] for h in hits] == sorted([h['score'] for h in hits], reverse=True)
        assert hits[0]['score'] == pytest.approx(1 / 62 + 1 / 61)
