"""预览 Markdown 知识块，不写数据库。运行：python -m scripts.preview_kb [文件名]"""

import argparse

from app.knowledge_base.documents import build_chunks
from app.knowledge_base.sources import KB_DIR, SOURCE_TYPES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="预览知识材料按标题生成的知识块")
    parser.add_argument("files", nargs="*", choices=sorted(SOURCE_TYPES), metavar="文件名")
    args = parser.parse_args(argv)

    for filename in args.files or SOURCE_TYPES:
        if filename not in SOURCE_TYPES:
            parser.error(f"未知知识材料：{filename}")
        content_type = SOURCE_TYPES[filename]
        markdown = (KB_DIR / filename).read_text(encoding="utf-8")
        chunks = build_chunks(markdown, content_type)
        print(f"{filename}  content_type={content_type}  知识块数={len(chunks)}")
        for index, chunk in enumerate(chunks, start=1):
            print(f"\n[{index}] {chunk.section_path}  正文长度={len(chunk.answer)}")
            print(chunk.answer)
        print()


if __name__ == "__main__":
    main()
