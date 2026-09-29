"""用真实问题预览 Milvus 检索结果。运行：python -m scripts.smoke_retrieval "问题"""

import argparse
import asyncio

from app.core import embeddings
from app.knowledge_base import milvus_client


def _search(vector: list[float]) -> list[dict]:
    """在工作线程中调用同步的 Milvus SDK。"""
    client = milvus_client.get_client()
    try:
        if not client.has_collection(milvus_client.COLLECTION, timeout=milvus_client.TIMEOUT):
            raise RuntimeError("knowledge 集合不存在，请先完成知识向量入库。")
        client.load_collection(milvus_client.COLLECTION, timeout=milvus_client.TIMEOUT)
        return milvus_client.search(client, vector, top_k=3)
    finally:
        client.close()


async def run(question: str) -> None:
    try:
        vector = await embeddings.embed_query(question)
        hits = await asyncio.to_thread(_search, vector)
        if not hits:
            raise RuntimeError("Milvus 没有返回知识块。")
        print(f"问题：{question}\n")
        for index, hit in enumerate(hits, start=1):
            print(f"[{index}] ID={hit['id']}  相似度={hit['score']:.4f}")
            print(f"标题：{hit['question']}")
            print(f"分类：{hit['category']}")
            print(f"来源：{hit['section_path']}")
            print(f"正文：{hit['answer']}\n")
    finally:
        await embeddings.close_client()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="查看一个问题在知识库中的前 3 条检索结果")
    parser.add_argument("question", help="要检索的用户问题")
    args = parser.parse_args(argv)
    asyncio.run(run(args.question))


if __name__ == "__main__":
    main()
