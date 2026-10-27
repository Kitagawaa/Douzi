"""用真实问题预览 Milvus 检索结果。运行：python -m scripts.smoke_retrieval "问题"""

import argparse
import asyncio

from app.core import embeddings
from app.knowledge_base import retrieval

async def run(question: str) -> None:
    try:
        hits = await retrieval.search_knowledge(question, top_k=3)
        if not hits:
            raise RuntimeError("没有可用知识证据。")
        print(f"问题：{question}\n")
        for index, hit in enumerate(hits, start=1):
            print(f"[{index}] ID={hit['id']}  精排分数={hit['score']:.4f}")
            print(f"标题：{hit['questions']}")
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
