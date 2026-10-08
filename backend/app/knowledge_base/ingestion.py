"""上传的 Markdown 知识文件入库。"""

import logging
from collections.abc import AsyncIterable

from app.db import knowledge_repository
from app.knowledge_base.documents import build_chunks
from app.knowledge_base import vectorization


logger = logging.getLogger(__name__)
MAX_MARKDOWN_BYTES = 2 * 1024 * 1024


class MarkdownTooLargeError(ValueError):
    """上传的 Markdown 超过允许大小。"""


async def import_markdown(filename: str, markdown: str, content_type: str) -> list[int]:
    """复用现有切块规则，把一份文件原子写入 PostgreSQL 为 pending。"""
    chunks = build_chunks(markdown, content_type, source_file=filename)
    return await knowledge_repository.insert_file_chunks(filename, chunks)


async def upload_markdown(
    filename: str, content_type: str, body_parts: AsyncIterable[bytes],
) -> dict:
    """校验文件并入库；只向量化本次新增块，失败时保留 pending 供补跑。"""
    if (not filename.lower().endswith(".md") or len(filename) > 255
            or filename in {".md", "..md"}
            or any(char in filename for char in ("/", "\\", "\x00", "\n", "\r"))):
        raise ValueError("请选择文件名有效的 .md 文件。")
    content_type = content_type.strip()
    if not content_type or len(content_type) > 32 or any(ord(char) < 32 or ord(char) == 127 for char in content_type):
        raise ValueError("知识类型需填写 1～32 个字符，且不能包含换行或控制字符。")

    body = bytearray()
    async for part in body_parts:
        body.extend(part)
        if len(body) > MAX_MARKDOWN_BYTES:
            raise MarkdownTooLargeError("Markdown 文件不能超过 2 MB。")
    try:
        markdown = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Markdown 文件必须使用 UTF-8 编码。") from exc
    if not markdown.strip():
        raise ValueError("Markdown 文件内容为空。")

    chunk_ids = await import_markdown(filename, markdown, content_type)
    try:
        vectorized = await vectorization.vectorize_chunk_ids(chunk_ids)
        return {"source_file": filename, "imported": len(chunk_ids), "vectorized": vectorized}
    except Exception:
        logger.exception("上传的知识文件向量化失败")
        return {
            "source_file": filename, "imported": len(chunk_ids), "vectorized": 0,
            "warning": "文件已入库，但向量化未全部完成。请检查服务后使用“向量化待处理块”补跑。",
        }
