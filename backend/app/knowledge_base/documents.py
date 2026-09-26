"""将 Markdown 章节整理为待入库的知识块。"""

from dataclasses import dataclass

from app.knowledge_base.chunking import (
    apply_sentence_overlap, is_table_block, recursive_split, split_sections,
)


@dataclass
class Chunk:
    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool = False


def build_chunks(markdown: str, content_type: str, chunk_size: int = 400,
                 overlap: int = 60) -> list[Chunk]:
    """短章节保留完整正文；长章节拆分后保留相同标题信息。"""
    chunks = []
    for section in split_sections(markdown):
        answer = section.page_content.strip()
        if not answer:
            continue

        titles = [section.metadata[key] for key in ("h1", "h2", "h3", "h4")
                  if section.metadata.get(key)]
        questions = titles[-1] if titles else content_type
        category = " / ".join(titles[:-1]) if len(titles) > 1 else questions
        pieces = ([answer] if len(answer) <= chunk_size or is_table_block(answer) else
                  apply_sentence_overlap(recursive_split(answer, chunk_size), overlap))
        for piece in pieces:
            chunks.append(Chunk(
                category=category,
                questions=questions,
                answer=piece,
                section_path=" / ".join(titles),
                content_type=content_type,
            ))
    return chunks
