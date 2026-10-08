"""Milvus Standalone 的基础操作，不负责 Embedding 或 PostgreSQL 状态更新。

这里使用同步 SDK。异步业务接入时，应在线程中完成连接、操作与关闭，
避免直接阻塞事件循环，也不要跨线程共享客户端。
"""

import math
from collections.abc import Sequence
from typing import Any

from pymilvus import DataType, MilvusClient

from app.config import settings


COLLECTION = "knowledge"
DIM = 1024
TIMEOUT = 30.0
# VARCHAR 的长度单位是 UTF-8 字节，不是汉字个数。
TEXT_FIELDS = {
    "question": 8192,
    "answer": 65535,
    "category": 1024,
    "section_path": 2048,
    "content_type": 128,
}


def get_client(uri: str | None = None) -> MilvusClient:
    """创建连接；调用方使用完毕后调用 client.close() 释放资源。"""
    return MilvusClient(uri=uri or settings.milvus_uri, timeout=TIMEOUT)


def ensure_collection(client: MilvusClient, collection: str = COLLECTION) -> None:
    """创建并加载集合；已有集合只检查，不自动删除或改变结构。"""
    if settings.embed_dimensions != DIM:
        raise ValueError(f"知识库要求 {DIM} 维，请检查 Embedding 配置。")
    # 集合类似一张表：不存在时才定义结构并创建，已存在则跳过创建。
    if not client.has_collection(collection, timeout=TIMEOUT):
        # schema 只是字段设计图；ID 由 PostgreSQL 提供，不接收未定义字段。
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        # 主键沿用 PostgreSQL 的知识块 ID，重跑 upsert 时覆盖同一条记录。
        schema.add_field("id", DataType.INT64, is_primary=True)
        # 每块知识对应一个 1024 维向量。
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)
        # 为标题、正文、分类和来源信息逐个定义文本字段。
        for name, length in TEXT_FIELDS.items():
            schema.add_field(name, DataType.VARCHAR, max_length=length)
        # 配置 vector 的余弦相似度索引；此时还没有写入知识数据。
        indexes = client.prepare_index_params()
        indexes.add_index("vector", index_type="AUTOINDEX", metric_type="COSINE")
        # 到这里才真正向 Milvus 创建集合，使用上面的字段和索引配置。
        client.create_collection(
            collection, schema=schema, index_params=indexes,
            consistency_level="Strong", timeout=TIMEOUT,
        )

    description = client.describe_collection(collection, timeout=TIMEOUT)
    fields = {field["name"]: field for field in description["fields"]}
    expected = {"id": DataType.INT64, "vector": DataType.FLOAT_VECTOR,
                **{name: DataType.VARCHAR for name in TEXT_FIELDS}}
    valid = set(fields) == set(expected) and not description.get("auto_id", False)
    valid = valid and all(fields[name]["type"] == kind for name, kind in expected.items())
    valid = valid and fields["id"].get("is_primary", False)
    valid = valid and int(fields["vector"].get("params", {}).get("dim", 0)) == DIM
    valid = valid and all(
        int(fields[name].get("params", {}).get("max_length", 0)) >= length
        for name, length in TEXT_FIELDS.items()
    )
    if not valid:
        raise ValueError(f"Milvus 集合 {collection} 结构不匹配，请人工确认；未修改原集合。")
    indexes = client.list_indexes(collection, timeout=TIMEOUT)
    descriptions = [client.describe_index(collection, name, timeout=TIMEOUT) for name in indexes]
    if not any(index.get("field_name") == "vector" and index.get("metric_type") == "COSINE"
               for index in descriptions):
        raise ValueError(f"Milvus 集合 {collection} 缺少 vector 的 COSINE 索引。")
    client.load_collection(collection, timeout=TIMEOUT)


def _validate_vector(vector: Sequence[float]) -> None:
    if len(vector) != DIM:
        raise ValueError(f"向量必须为 {DIM} 维。")
    if any(not math.isfinite(value) for value in vector) or not any(vector):
        raise ValueError("COSINE 向量必须是非零向量，且不能包含 NaN 或无穷大。")


def upsert_vectors(
    client: MilvusClient, rows: list[dict[str, Any]], collection: str = COLLECTION,
) -> None:
    """批量写入；相同 ID 覆盖原记录，缺省来源元数据保存为空字符串。"""
    if not rows:
        return
    prepared = []
    for row in rows:
        _validate_vector(row["vector"])
        if type(row["id"]) is not int or not 0 < row["id"] < 2**63:
            raise ValueError("知识块 ID 必须为正的 INT64 整数。")
        record = {"id": row["id"], "vector": row["vector"]}
        for name, length in TEXT_FIELDS.items():
            value = row[name] if name in ("question", "answer") else row.get(name) or ""
            if not isinstance(value, str) or len(value.encode("utf-8")) > length:
                raise ValueError(f"字段 {name} 必须为字符串且不超过 {length} 字节。")
            record[name] = value
        prepared.append(record)
    # 全批校验完成后才发请求，避免前半批写入、后半批才发现格式错误。
    client.upsert(collection, prepared, timeout=TIMEOUT)


def delete_vector(client: MilvusClient, chunk_id: int, collection: str = COLLECTION) -> None:
    """按 PostgreSQL 知识块 ID 删除向量；集合尚不存在时无需操作。"""
    if not client.has_collection(collection, timeout=TIMEOUT):
        return
    client.delete(collection, ids=[chunk_id], timeout=TIMEOUT)


def delete_vectors(
    client: MilvusClient, chunk_ids: list[int], collection: str = COLLECTION,
    batch_size: int = 100,
) -> None:
    """分批按主键删除一个文件的向量；中断后重试同一批 ID 是安全的。"""
    if not chunk_ids:
        return
    if batch_size < 1:
        raise ValueError("batch_size 必须大于 0。")
    if not client.has_collection(collection, timeout=TIMEOUT):
        return
    for start in range(0, len(chunk_ids), batch_size):
        client.delete(collection, ids=chunk_ids[start:start + batch_size], timeout=TIMEOUT)


def search(
    client: MilvusClient, vector: list[float], top_k: int,
    collection: str = COLLECTION,
) -> list[dict[str, Any]]:
    """返回最相近的知识；COSINE 分数越大越相似，阈值过滤由检索业务层处理。"""
    _validate_vector(vector)
    if type(top_k) is not int or not 1 <= top_k <= 16384:
        raise ValueError("top_k 必须为 1 到 16384 的整数。")
    results = client.search(
        collection, data=[vector], anns_field="vector", limit=top_k,
        output_fields=list(TEXT_FIELDS), search_params={"metric_type": "COSINE"},
        consistency_level="Strong", timeout=TIMEOUT,
    )
    return [
        {"id": hit["id"], "score": float(hit["distance"]),
         **{name: hit["entity"][name] for name in TEXT_FIELDS}}
        for hit in results[0]
    ]


def count(client: MilvusClient, collection: str = COLLECTION) -> int:
    """读取当前可见记录数，使用强一致性确保刚写入的数据可见。"""
    result = client.query(
        collection, filter="", output_fields=["count(*)"],
        consistency_level="Strong", timeout=TIMEOUT,
    )
    return int(result[0]["count(*)"])


def collection_status(client: MilvusClient, collection: str = COLLECTION) -> tuple[bool, int]:
    """只读集合是否存在及当前记录数；不存在时不创建集合。"""
    if not client.has_collection(collection, timeout=TIMEOUT):
        return False, 0
    return True, count(client, collection)


def list_vector_ids(client: MilvusClient, collection: str = COLLECTION) -> tuple[bool, set[int]]:
    """分批读取主键，不读取正文或向量；异常时也关闭迭代器。"""
    if not client.has_collection(collection, timeout=TIMEOUT):
        return False, set()
    iterator = client.query_iterator(
        collection, batch_size=1000, filter="", output_fields=["id"],
        consistency_level="Strong", timeout=TIMEOUT,
    )
    ids = set()
    try:
        while batch := iterator.next():
            ids.update(row["id"] for row in batch)
    finally:
        iterator.close()
    return True, ids
