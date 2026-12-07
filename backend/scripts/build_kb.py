"""切分知识材料并写入 PostgreSQL。运行：python -m scripts.build_kb"""

import asyncio

from app.knowledge_base.ingestion import import_markdown
from app.knowledge_base.sources import KB_DIR, SOURCE_NAMES, SOURCE_TYPES


async def main() -> None:
    total = 0
    for filename, content_type in SOURCE_TYPES.items():
        markdown = (KB_DIR / filename).read_text(encoding="utf-8")
        result = await import_markdown(SOURCE_NAMES[filename], markdown, content_type)
        imported = len(result["chunk_ids"])
        total += imported
        print(f"{filename}：新增 {imported} 块，跳过 {result['skipped']} 块")
    print(f"导入完成：共 {total} 个知识块，状态为 pending。")


if __name__ == "__main__":
    asyncio.run(main())
