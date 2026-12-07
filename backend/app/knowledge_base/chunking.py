"""Markdown 知识材料的文本切分。"""

import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]
CJK_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "!", "?", ";", "，", " ", ""]
SENTENCES = re.compile(r"[^。！？!?…\n]*[。！？!?…\n]|[^。！？!?…\n]+$")


def split_sections(markdown: str) -> list[Document]:
    """按标题拆分 Markdown，正文和标题层级保存在 Document 中。"""
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=True)
    return splitter.split_text(markdown)


def recursive_split(text: str, chunk_size: int) -> list[str]:
    """优先沿段落、句子边界拆分，必要时按字符拆分。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0,
        separators=CJK_SEPARATORS,
        keep_separator="end",
        length_function=len,
    )
    return splitter.split_text(text)


def apply_sentence_overlap(chunks: list[str], overlap: int) -> list[str]:
    """把上一块结尾的完整句子放到下一块开头。"""
    if not chunks or overlap <= 0:
        return list(chunks)
    result = [chunks[0]]
    for previous, current in zip(chunks, chunks[1:]):
        sentences = SENTENCES.findall(previous)
        suffix: list[str] = []
        for sentence in reversed(sentences):
            if suffix and len(sentence) + sum(map(len, suffix)) > overlap:
                break
            suffix.insert(0, sentence)
        result.append("".join(suffix) + current)
    return result


def is_table_block(text: str) -> bool:
    """识别带表头与分隔行的 Markdown 表格。"""
    lines = text.splitlines()
    return any(_is_table_header(lines, index) for index in range(len(lines) - 1))


def _is_table_header(lines: list[str], index: int) -> bool:
    return (
        index + 1 < len(lines)
        and lines[index].lstrip().startswith("|")
        and "-" in lines[index + 1]
        and re.fullmatch(r"[\s|:-]+", lines[index + 1]) is not None
    )


def split_table_rows(table_md: str, max_rows: int) -> list[str]:
    """表格按数据行分组并复制表头；表格周围的正文单独返回，保持原顺序。"""
    if max_rows <= 0:
        raise ValueError("max_rows 必须大于 0")

    lines = table_md.splitlines()
    pieces: list[str] = []
    index = 0
    prose_start = 0
    while index < len(lines):
        if not _is_table_header(lines, index):
            index += 1
            continue

        prose = "\n".join(lines[prose_start:index]).strip()
        if prose:
            pieces.append(prose)
        header = lines[index:index + 2]
        index += 2
        row_start = index
        # 空行、普通正文或下一张表的表头都结束当前表格。
        while (index < len(lines) and lines[index].lstrip().startswith("|")
               and not _is_table_header(lines, index)):
            index += 1
        rows = lines[row_start:index]
        if not rows:
            pieces.append("\n".join(header).strip())
        for start in range(0, len(rows), max_rows):
            pieces.append("\n".join(header + rows[start:start + max_rows]).strip())
        prose_start = index

    prose = "\n".join(lines[prose_start:]).strip()
    if prose:
        pieces.append(prose)
    return pieces
