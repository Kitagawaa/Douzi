"""汇总 PostgreSQL 与 Milvus 的只读状态及 ID 核对结果。"""

import asyncio

from app.db import knowledge_repository
from app.knowledge_base import milvus_client


def _read_collection_status() -> tuple[bool, int]:
    client = milvus_client.get_client()
    try:
        return milvus_client.collection_status(client)
    finally:
        client.close()


async def get_status() -> dict:
    database = await knowledge_repository.knowledge_status()
    exists, vector_count = await asyncio.to_thread(_read_collection_status)
    done = database["done"]
    return {
        "collection": milvus_client.COLLECTION,
        "exists": exists,
        "vector_count": vector_count,
        "done": done,
        "pending": database["pending"],
        "difference": vector_count - done,
        "counts_match": exists and vector_count == done,
    }


def _read_vector_ids() -> tuple[bool, set[int]]:
    client = milvus_client.get_client()
    try:
        return milvus_client.list_vector_ids(client)
    finally:
        client.close()


async def audit_ids() -> dict:
    """比对已完成块与向量主键，异常列表仅返回前 20 个 ID。"""
    done_ids = await knowledge_repository.list_vectorized_chunk_ids()
    exists, vector_ids = await asyncio.to_thread(_read_vector_ids)
    missing = done_ids - vector_ids
    orphan = vector_ids - done_ids
    return {
        "collection": milvus_client.COLLECTION,
        "exists": exists,
        "done": len(done_ids),
        "vector_count": len(vector_ids),
        "missing_count": len(missing),
        "orphan_count": len(orphan),
        "missing_ids": sorted(missing)[:20],
        "orphan_ids": sorted(orphan)[:20],
    }
