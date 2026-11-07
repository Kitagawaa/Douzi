"""Milvus Standalone 的基础操作，不负责 Embedding 或 PostgreSQL 状态更新。

在线检索使用异步客户端；同步接口用于建库、入库及管理脚本。
"""

import json
import math
from collections.abc import Sequence
from typing import Any

from pymilvus import AnnSearchRequest, AsyncMilvusClient, RRFRanker, DataType, Function, FunctionType, MilvusClient

from app.common.config import settings


COLLECTION = "knowledge"
DIM = 1024
TIMEOUT = 30.0
# 拼接后的 text 有独立长度上限；各原文字段分别合法，不代表拼接后仍合法。
SEARCH_TEXT_MAX_BYTES = 65535
# jieba 切分中文，lowercase 将英文词项转小写
# 该规则用于 BM25 入库和查询分析，不修改保存的原文或 Embedding 输入。
ANALYZER = {"tokenizer": "jieba", "filter": ["lowercase"]}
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


def get_async_client(uri: str | None = None) -> AsyncMilvusClient:
    """在当前事件循环创建检索客户端，调用方负责 await client.close()。"""
    return AsyncMilvusClient(uri=uri or settings.milvus_uri, timeout=TIMEOUT)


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
        # text 是“分类 + 问题 + 答案”的副本；开启分析器后才能供 BM25 分词使用。
        schema.add_field("text", DataType.VARCHAR, max_length=SEARCH_TEXT_MAX_BYTES,
                         enable_analyzer=True, analyzer_params=ANALYZER)
        # sparse 只声明输出字段，写入时无需由应用提供其数值。
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        # 将 text 和 sparse 连起来：Milvus 写入文本时自动生成 BM25 稀疏表示。
        # 函数须随 schema 在创建集合时注册，不能只添加字段就期待自动生成。
        schema.add_function(Function(
            name="text_to_bm25", function_type=FunctionType.BM25,
            input_field_names=["text"], output_field_names=["sparse"],
        ))
        # 两种索引对应同一知识块，sparse 由 Milvus 自动生成。
        indexes = client.prepare_index_params()
        indexes.add_index("vector", index_type="AUTOINDEX", metric_type="COSINE")
        indexes.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        # 到这里才真正向 Milvus 创建集合，使用上面的字段和索引配置。
        client.create_collection(
            collection, schema=schema, index_params=indexes,
            consistency_level="Strong", timeout=TIMEOUT,
        )

    # 新建与已有集合都检查：防止误用旧的纯向量结构，或字段同名但分析规则不同。
    description = client.describe_collection(collection, timeout=TIMEOUT)
    fields = {field["name"]: field for field in description["fields"]}
    expected = {"id": DataType.INT64, "vector": DataType.FLOAT_VECTOR,
                "text": DataType.VARCHAR, "sparse": DataType.SPARSE_FLOAT_VECTOR,
                **{name: DataType.VARCHAR for name in TEXT_FIELDS}}
    valid = set(fields) == set(expected) and not description.get("auto_id", False)
    valid = valid and all(fields[name]["type"] == kind for name, kind in expected.items())
    valid = valid and fields["id"].get("is_primary", False)
    valid = valid and int(fields["vector"].get("params", {}).get("dim", 0)) == DIM
    valid = valid and all(
        int(fields[name].get("params", {}).get("max_length", 0)) >= length
        for name, length in TEXT_FIELDS.items()
    )
    # 先确认字段齐全再访问 text，避免旧集合缺字段时抛出 KeyError。
    if valid:
        params = fields["text"].get("params", {})
        analyzer = params.get("analyzer_params", {})
        # SDK 返回的分析器配置可能是 JSON 字符串，转成字典后比较实际配置。
        if isinstance(analyzer, str):
            try:
                analyzer = json.loads(analyzer)
            except ValueError:
                analyzer = None
        valid = (
            not description.get("enable_dynamic_field", False)
            and int(params.get("max_length", 0)) >= SEARCH_TEXT_MAX_BYTES
            and params.get("enable_analyzer") in (True, "true")
            and analyzer == ANALYZER
            # 不依赖函数的自定义名称，只检查类型及 text → sparse 的绑定关系。
            and any(
                fn.get("type") == FunctionType.BM25
                and list(fn.get("input_field_names", [])) == ["text"]
                and list(fn.get("output_field_names", [])) == ["sparse"]
                for fn in description.get("functions", [])
            )
        )
    if not valid:
        raise ValueError(f"Milvus 集合 {collection} 结构不匹配，请人工确认；未修改原集合。")
    # 字段和函数正确还不够：必须同时存在语义索引和 BM25 稀疏倒排索引。
    indexes = client.list_indexes(collection, timeout=TIMEOUT)
    descriptions = [client.describe_index(collection, name, timeout=TIMEOUT) for name in indexes]
    if not any(index.get("field_name") == "vector" and index.get("metric_type") == "COSINE"
               for index in descriptions):
        raise ValueError(f"Milvus 集合 {collection} 缺少 vector 的 COSINE 索引。")
    if not any(index.get("field_name") == "sparse"
               and index.get("metric_type") == "BM25"
               and index.get("index_type") == "SPARSE_INVERTED_INDEX"
               for index in descriptions):
        raise ValueError(f"Milvus 集合 {collection} 缺少 sparse 的 BM25 索引。")
    client.load_collection(collection, timeout=TIMEOUT)


def build_search_text(category: str, question: str, answer: str) -> str:
    """dense 与 BM25 共用同一文本；保留原文大小写，分词时再归一化。"""
    for name, value in (("category", category), ("question", question), ("answer", answer)):
        if not isinstance(value, str) or len(value.encode("utf-8")) > TEXT_FIELDS[name]:
            raise ValueError(f"字段 {name} 必须为字符串且不超过 {TEXT_FIELDS[name]} 字节。")
    # 短答案（如“支持”）缺少主题，拼上分类和问题补齐上下文；换行保持现有格式。
    text = f"{category}\n{question}\n{answer}"
    # 按 UTF-8 字节计数，包含拼接的换行；不截断，以免丢失关键知识。
    if len(text.encode("utf-8")) > SEARCH_TEXT_MAX_BYTES:
        raise ValueError(f"拼接字段 text 不得超过 {SEARCH_TEXT_MAX_BYTES} 字节。")
    return text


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
        # 与 Embedding 共用拼接规则，避免两路索引使用不同内容；不传 sparse，由服务生成。
        record["text"] = build_search_text(record["category"], record["question"], record["answer"])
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


def search_hybrid(client: MilvusClient, vector: list[float], question: str, top_k: int,
                  *, recall_k: int = 50, rrf_k: int = 60,
                  collection: str = COLLECTION) -> list[dict[str, Any]]:
    """两路独立召回后融合排名；返回 RRF 分数，不是 COSINE 相似度。"""
    _validate_vector(vector)
    if type(top_k) is not int or not 1 <= top_k <= 16384:
        raise ValueError("top_k 必须为 1 到 16384 的整数。")
    # Milvus 3.0 对全空集合的 hybrid_search 会报 unsupported ID type，显式处理空库。
    if count(client, collection) == 0:
        return []
    # 创建请求不会执行查询，hybrid_search 才执行两路召回、去重与融合。
    requests = [
        AnnSearchRequest([vector], "vector", {"metric_type": "COSINE"}, limit=recall_k),
        AnnSearchRequest([question], "sparse", {"metric_type": "BM25"}, limit=recall_k),
    ]
    results = client.hybrid_search(
        collection, reqs=requests, ranker=RRFRanker(k=rrf_k), limit=top_k,
        consistency_level="Strong", timeout=TIMEOUT,
    )
    return [{"id": h["id"], "score": float(h["distance"])} for h in results[0]]


def search_single(client: MilvusClient, query: list[float] | str, top_k: int,
                  *, field: str, collection: str = COLLECTION) -> list[dict[str, Any]]:
    """评测用单路召回；仅按各自分数排序，不应用阈值。"""
    if field not in ("vector", "sparse"):
        raise ValueError("单路检索字段必须为 vector 或 sparse。")
    if type(top_k) is not int or not 1 <= top_k <= 16384:
        raise ValueError("top_k 必须为 1 到 16384 的整数。")
    if field == "vector":
        _validate_vector(query)
    results = client.search(
        collection, data=[query], anns_field=field, limit=top_k,
        search_params={"metric_type": "COSINE" if field == "vector" else "BM25"},
        consistency_level="Strong", timeout=TIMEOUT,
    )
    return [{"id": h["id"], "score": float(h["distance"])} for h in results[0]]


async def search_hybrid_async(
    client: AsyncMilvusClient, vector: list[float], question: str, top_k: int, *,
    recall_k: int = 50, rrf_k: int = 60, collection: str = COLLECTION,
) -> list[dict[str, Any]]:
    """异步两路召回与 RRF 融合，参数及返回格式与同步接口一致。"""
    _validate_vector(vector)
    if type(top_k) is not int or not 1 <= top_k <= 16384:
        raise ValueError("top_k 必须为 1 到 16384 的整数。")
    # 同步接口同样保留此检查，避免 Milvus 3.0 对全空集合混合检索报错。
    rows = await client.query(collection, filter="", output_fields=["count(*)"],
                              consistency_level="Strong", timeout=TIMEOUT)
    if int(rows[0]["count(*)"]) == 0:
        return []
    requests = [
        AnnSearchRequest([vector], "vector", {"metric_type": "COSINE"}, limit=recall_k),
        AnnSearchRequest([question], "sparse", {"metric_type": "BM25"}, limit=recall_k),
    ]
    results = await client.hybrid_search(
        collection, reqs=requests, ranker=RRFRanker(k=rrf_k), limit=top_k,
        consistency_level="Strong", timeout=TIMEOUT,
    )
    return [{"id": h["id"], "score": float(h["distance"])} for h in results[0]]


async def search_single_async(
    client: AsyncMilvusClient, query: list[float] | str, top_k: int, *,
    field: str, collection: str = COLLECTION,
) -> list[dict[str, Any]]:
    """异步单路召回，供四策略评测使用。"""
    if field not in ("vector", "sparse"):
        raise ValueError("单路检索字段必须为 vector 或 sparse。")
    if type(top_k) is not int or not 1 <= top_k <= 16384:
        raise ValueError("top_k 必须为 1 到 16384 的整数。")
    if field == "vector":
        _validate_vector(query)
    results = await client.search(
        collection, data=[query], anns_field=field, limit=top_k,
        search_params={"metric_type": "COSINE" if field == "vector" else "BM25"},
        consistency_level="Strong", timeout=TIMEOUT,
    )
    return [{"id": h["id"], "score": float(h["distance"])} for h in results[0]]
