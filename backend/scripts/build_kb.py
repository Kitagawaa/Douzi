"""切分知识材料并写入 PostgreSQL。运行：python -m scripts.build_kb"""

import asyncio

from app.db import knowledge_repository
from app.knowledge_base.documents import build_chunks
from app.knowledge_base.sources import KB_DIR, SOURCE_NAMES, SOURCE_TYPES


async def main() -> None:
    existing = await knowledge_repository.count_chunks_by_content_types(set(SOURCE_TYPES.values()))
    if existing:
        print(f"已存在 {existing} 个知识块，跳过导入以避免重复。")
        return

    total = 0
    for filename, content_type in SOURCE_TYPES.items():
        markdown = (KB_DIR / filename).read_text(encoding="utf-8")
        chunks = build_chunks(markdown, content_type, source_file=SOURCE_NAMES[filename])
        ids = []
        for chunk in chunks:
            ids.append(await knowledge_repository.insert_knowledge_chunk(chunk))
        for index, chunk_id in enumerate(ids):
            prev_id = ids[index - 1] if index > 0 else None
            next_id = ids[index + 1] if index + 1 < len(ids) else None
            await knowledge_repository.set_chunk_neighbors(chunk_id, prev_id, next_id)
        total += len(ids)
        print(f"{filename}：导入并连接 {len(ids)} 个知识块")
    print(f"导入完成：共 {total} 个知识块，状态为 pending。")


if __name__ == "__main__":
    asyncio.run(main())
