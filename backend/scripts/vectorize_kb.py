"""把 pending 知识块写入 Milvus。运行：python -m scripts.vectorize_kb"""

import asyncio
import sys

from app.core import embeddings
from app.db import knowledge_repository
from app.db.session import engine
from app.knowledge_base import vectorization


async def main() -> None:
    try:
        completed = await vectorization.vectorize_pending()
        remaining = await knowledge_repository.count_pending_chunks()
        print(f"本次向量化 {completed} 块；剩余 pending：{remaining} 块。")
    except Exception as error:
        print(f"向量化中断：{error}", file=sys.stderr)
        try:
            remaining = await knowledge_repository.count_pending_chunks()
        except Exception:
            pass
        else:
            print(f"剩余 pending：{remaining} 块。", file=sys.stderr)
        raise
    finally:
        try:
            await embeddings.close_client()
        finally:
            await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
