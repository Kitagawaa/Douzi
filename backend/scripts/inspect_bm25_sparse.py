"""临时集合观察 BM25：在 backend 运行 python -m scripts.inspect_bm25_sparse。

不调用 Embedding，不修改 knowledge。TF 汇总不是 sparse 字段导出。
"""
from collections import Counter
import json
import os
from uuid import uuid4

from pymilvus import DataType, Function, FunctionType, MilvusClient, MilvusException

ANALYZER = {"tokenizer": "jieba", "filter": ["lowercase"]}
TEXTS = ["BR100支持降噪降噪", "BR300支持防水", "BR100 的耳机支持降噪。"]


def show(label, value):
    print(label, json.dumps(value, ensure_ascii=False, indent=2))


def main():
    client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"), timeout=30)
    name = f"test_bm25_inspect_{uuid4().hex}"
    try:
        print("Milvus:", client.get_server_version(), "临时集合:", name)
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("text", DataType.VARCHAR, max_length=65535,
                         enable_analyzer=True, analyzer_params=ANALYZER)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(name="bm25", function_type=FunctionType.BM25,
                                     input_field_names=["text"], output_field_names=["sparse"]))
        indexes = client.prepare_index_params()
        indexes.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client.create_collection(name, schema=schema, index_params=indexes,
                                 consistency_level="Strong", timeout=30)
        for text in TEXTS:
            result = client.run_analyzer(texts=text, analyzer_params=ANALYZER,
                                         with_hash=True, timeout=30)
            # 服务器给出真实词项和 hash；本地统计次数，展示 TF 稀疏表示。
            tokens = [token.dict for token in result.tokens]
            show("原文:", text)
            show("实际分词与编号:", tokens)
            frequencies = Counter(token["hash"] for token in tokens)
            show("按实际 hash 汇总的 TF（非 sparse 字段导出）:",
                 {key: float(value) for key, value in frequencies.items()})
        client.upsert(name, [{"id": i, "text": text} for i, text in enumerate(TEXTS, 1)], timeout=30)
        # 尝试真正读取字段，不能将上面的本地汇总冒充数据库输出。
        try:
            show("直接读取 sparse:", client.query(name, filter="id > 0",
                                                 output_fields=["id", "sparse"], timeout=30))
        except MilvusException as exc:
            message = str(exc)
            if "sparse" not in message.lower() or not any(
                word in message.lower() for word in ("output", "return", "retriev", "function")
            ):
                raise
            print("服务拒绝直接读取 sparse:", message)
        hits = client.search(name, data=["br100 降噪"], anns_field="sparse", limit=3,
                             search_params={"metric_type": "BM25"},
                             output_fields=["text"], timeout=30)[0]
        show("实际 BM25 查询结果（distance 为相关性分数，不是词频）:", hits)
        assert hits and hits[0]["id"] in (1, 3)
    finally:
        try:
            if client.has_collection(name, timeout=30):
                client.drop_collection(name, timeout=30)
            assert not client.has_collection(name, timeout=30)
            print("临时集合已清理:", name)
        finally:
            client.close()


if __name__ == "__main__":
    main()
