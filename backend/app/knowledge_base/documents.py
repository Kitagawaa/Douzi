"""将 Markdown 章节整理为待入库的知识块。"""

from dataclasses import dataclass
import hashlib
import json

from app.knowledge_base.chunking import (
    apply_sentence_overlap, is_table_block, recursive_split, split_sections, split_table_rows,
)

KEY_CLAUSE_MARKER = "[关键条款]"


@dataclass
class Chunk:
    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool = False
    source_file: str | None = None
    # 切块过程的预览信息，不作为数据库字段保存。
    is_table: bool = False
    is_long_text_split: bool = False
    has_sentence_overlap: bool = False


def build_chunks(markdown: str, content_type: str, chunk_size: int = 400,
                 overlap: int = 60, table_max_rows: int = 20,
                 source_file: str | None = None) -> list[Chunk]:
    """正文按长度拆分，表格按完整行拆分；各块保留相同标题信息。"""
    chunks = []
    for section in split_sections(markdown):
        answer = section.page_content.strip()
        if not answer:
            continue

        raw_titles = [section.metadata[key] for key in ("h1", "h2", "h3", "h4")
                      if section.metadata.get(key)]
        # 标题末尾的显式标记作用于本节及子章节；保存标题时去掉标记。
        is_key_clause = any(title.endswith(KEY_CLAUSE_MARKER) for title in raw_titles)
        titles = [title.removesuffix(KEY_CLAUSE_MARKER).rstrip() for title in raw_titles]
        questions = titles[-1] if titles else content_type
        category = " / ".join(titles[:-1]) if len(titles) > 1 else questions
        # 先分开表格和普通文字，防止含表格的长正文跳过长度限制。
        for part in split_table_rows(answer, table_max_rows):
            is_table = is_table_block(part)
            originals = (recursive_split(part, chunk_size)
                         if not is_table and len(part) > chunk_size else [part])
            pieces = apply_sentence_overlap(originals, overlap)
            for original, piece in zip(originals, pieces):
                chunks.append(Chunk(
                    category=category,
                    questions=questions,
                    answer=piece,
                    section_path=" / ".join(titles),
                    content_type=content_type,
                    is_key_clause=is_key_clause,
                    source_file=source_file,
                    is_table=is_table,
                    is_long_text_split=len(originals) > 1,
                    has_sentence_overlap=len(piece) > len(original),
                ))
    return chunks


def chunk_fingerprint(category: str, questions: str, answer: str) -> str:
    """对实际保存的分类、问法和正文计算内容指纹，不清除标点或空白。"""
    content = json.dumps([category, questions, answer], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
