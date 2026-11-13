"""从命令行整理问题池原话。"""

import argparse
import asyncio

from app.core.llm import get_chat_model
from app.db.session import engine
from app.services.review_queue import process_pending


async def run(limit: int) -> None:
    """使用现有聊天模型执行批处理并输出数量。"""
    model = get_chat_model()
    try:
        stats = await process_pending(model, limit)
        print(f"新建 {stats['created']} 条，归并 {stats['merged']} 条，待重试 {stats['skipped']} 条。")
    finally:
        await model.root_async_client.close()
        await engine.dispose()


def main() -> None:
    """读取批量上限并启动手动归并。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="本次最多读取的未归并条数，默认 50")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须大于 0")
    asyncio.run(run(args.limit))


if __name__ == "__main__":
    main()
