"""上传的 Markdown 知识文件入库。"""

import logging
from collections.abc import AsyncIterable
from sqlalchemy.exc import SQLAlchemyError

from app.db import knowledge_repository
from app.db.models import KnowledgeChunk
from app.db.session import get_session
from app.knowledge_base.documents import build_chunks, chunk_fingerprint
from app.knowledge_base import vectorization


logger = logging.getLogger(__name__)
MAX_MARKDOWN_BYTES = 2 * 1024 * 1024


class MarkdownTooLargeError(ValueError):
    """上传的 Markdown 超过允许大小。"""


async def import_markdown(filename: str, markdown: str, content_type: str) -> dict:
    """切块并计算指纹，将本次新增内容原子写入 PostgreSQL 为 pending。"""
    chunks = build_chunks(markdown, content_type, source_file=filename)
    if not chunks:
        raise ValueError("文件没有可入库的知识块。")
    if not filename:
        raise ValueError("来源文件名不能为空。")

    # 计算切块数据指纹
    fingerprints = [chunk_fingerprint(chunk.category, chunk.questions, chunk.answer) for chunk in chunks]

    # 锁、查重、写入和关联共用一个事务；出错时整次入库回滚。
    async with get_session() as session:
        # 获取文件级别的事物锁
        await knowledge_repository.lock_source_file(session, filename)
        # 查询文件名和对应切块数据指纹
        seen = await knowledge_repository.get_existing_fingerprints(session, filename, fingerprints)
        rows: list[KnowledgeChunk | None] = []
        for chunk, fingerprint in zip(chunks, fingerprints, strict=True):
            if fingerprint in seen:
                # 保留空位置，后续不能跨过重复块连接新增块。
                rows.append(None)
                continue
            # 同时跳过数据库已有内容与本次上传内部的重复内容。
            seen.add(fingerprint)
            rows.append(KnowledgeChunk(
                source_file=filename, category=chunk.category, questions=chunk.questions,
                answer=chunk.answer, section_path=chunk.section_path, content_type=chunk.content_type,
                is_key_clause=chunk.is_key_clause, fingerprint=fingerprint,
            ))

        new_rows = [row for row in rows if row is not None]
        await knowledge_repository.insert_chunks(session, new_rows)
        # flush 后已有实际 ID；只连接原文中连续新增的块，旧块保持不变。
        for previous, following in zip(rows, rows[1:]):
            if previous is not None and following is not None:
                previous.next_chunk_id = following.id
                following.prev_chunk_id = previous.id
        result = {"chunk_ids": [row.id for row in new_rows], "skipped": len(chunks) - len(new_rows)}
    return result


def _validate_upload_metadata(filename: str, content_type: str) -> str:
    """校验文件名与知识类型，返回去掉首尾空白的类型。"""
    # 只接受文件名，不接受路径；长度与数据库字段限制保持一致。
    invalid_filename = (
        not filename.lower().endswith(".md")
        or len(filename) > 255
        or filename in {".md", "..md"}
        or any(char in filename for char in ("/", "\\", "\x00", "\n", "\r"))
    )
    if invalid_filename:
        raise ValueError("请选择文件名有效的 .md 文件。")

    content_type = content_type.strip()
    # 禁止换行、制表符等 ASCII 控制字符，以及 DEL。
    has_control_character = any(ord(char) < 32 or ord(char) == 127 for char in content_type)
    if not 1 <= len(content_type) <= 32 or has_control_character:
        raise ValueError("知识类型需填写 1～32 个字符，且不能包含换行或控制字符。")
    return content_type


async def _read_markdown(body_parts: AsyncIterable[bytes]) -> str:
    """限量读取上传内容，解码为非空 Markdown。"""
    body = bytearray()
    async for part in body_parts:
        # 边读取边限量，避免把超大上传文件完整读入内存。
        if len(body) + len(part) > MAX_MARKDOWN_BYTES:
            raise MarkdownTooLargeError("Markdown 文件不能超过 2 MB。")
        body.extend(part)
    try:
        # utf-8-sig 同时兼容普通 UTF-8 与带 BOM 的 Markdown。
        markdown = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Markdown 文件必须使用 UTF-8 编码。") from exc
    if not markdown.strip():
        raise ValueError("Markdown 文件内容为空。")
    return markdown


async def upload_markdown(
    filename: str, content_type: str, body_parts: AsyncIterable[bytes],
) -> dict:
    """校验上传、查重入库，再向量化新增块，返回各阶段的处理数量。

    入库异常交给 API 转换为错误响应；向量化失败则返回警告，保留已入库数据。
    """
    # 校验文件名和知识类型，并去掉类型首尾的空白。
    content_type = _validate_upload_metadata(filename, content_type)
    # 限量读取文件，按 UTF-8 解码并检查内容是否为空。
    markdown = await _read_markdown(body_parts)

    # 切块并查重入库；返回时事务已提交，新增块为 pending，重复块保持不变。
    import_result = await import_markdown(filename, markdown, content_type)
    # 这里只包含本次新增 ID，不能把跳过的旧块再次送去向量化。
    chunk_ids = import_result["chunk_ids"]
    # imported 是实际新增数，skipped 是重复数，vectorized 是已回填 done 的数量。
    result = {"source_file": filename, "imported": len(chunk_ids), "skipped": import_result["skipped"], "vectorized": 0}
    # 全部重复时直接返回成功，不调用 Embedding 或 Milvus。
    if not chunk_ids:
        return result

    try:
        # 在入库事务外，将入库的切块进行向量化，避免等待外部服务期间占用文件锁。
        result["vectorized"] = await vectorization.vectorize_chunk_ids(chunk_ids)
    except Exception:
        # 原文已提交，不能因向量化失败撤销入库；尚未完成的块保留 pending 供补跑。
        logger.exception("上传的知识文件向量化失败")
        result["warning"] = "文件已入库，但向量化未全部完成。请检查服务后使用“向量化待处理块”补跑。"
        # 失败前可能已有部分块完成，按本次新增 ID 查询实际进度。
        try:
            result["vectorized"] = await knowledge_repository.count_vectorized_chunks_by_ids(chunk_ids)
        except SQLAlchemyError:
            # 数据库也不可用时，用 None 表示完成数未知，避免误报为 0。
            logger.exception("无法查询本次上传的向量化完成数")
            result["vectorized"] = None
    # 成功返回处理数量；向量化失败时额外携带 warning，由页面提示补跑。
    return result
