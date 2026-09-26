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
    if not chunks:
        return []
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
    return any(
        line.lstrip().startswith("|")
        and "-" in lines[index + 1]
        and re.fullmatch(r"[\s|:-]+", lines[index + 1]) is not None
        for index, line in enumerate(lines[:-1])
    )


def split_table_rows(table_md: str, max_rows: int) -> list[str]:
    """TODO：仅当表格过长时按行拆分，并在每块保留表头。"""
    raise NotImplementedError("表格按行拆分尚未实现")
