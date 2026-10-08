"""知识块管理：协调 PostgreSQL 原文与 Milvus 向量。"""

import asyncio

from app.db import knowledge_repository
from app.knowledge_base import milvus_client


def _delete_vector(chunk_id: int) -> None:
    client = milvus_client.get_client()
    try:
        milvus_client.delete_vector(client, chunk_id)
    finally:
        client.close()


def _delete_vectors(chunk_ids: list[int]) -> None:
    client = milvus_client.get_client()
    try:
        milvus_client.delete_vectors(client, chunk_ids)
    finally:
        client.close()


async def delete_knowledge_file(source_file: str) -> None:
    """向量分批删除完毕后，一次事务删除文件全部原文。"""
    chunk_ids = await knowledge_repository.list_file_chunk_ids(source_file)
    if not chunk_ids:
        raise FileNotFoundError("知识文件不存在。")
    await asyncio.to_thread(_delete_vectors, chunk_ids)
    await knowledge_repository.delete_file_chunks(source_file)


async def delete_knowledge_chunk(source_file: str, chunk_id: int) -> None:
    """先删向量，再原子地修复前后关联并删除 PostgreSQL 原文。"""
    row = await knowledge_repository.get_knowledge_chunk(chunk_id, source_file)
    if row is None:
        raise FileNotFoundError("知识块不存在。")
    await asyncio.to_thread(_delete_vector, row.id)
    if not await knowledge_repository.delete_knowledge_chunk(chunk_id, source_file):
        raise FileNotFoundError("知识块不存在。")
