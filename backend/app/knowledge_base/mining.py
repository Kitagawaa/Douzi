"""历史对话抽取、问题文本查重，以及候选审核入库。"""

from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import date
import json
import logging
import re
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.prompts import KNOWLEDGE_MINING_PROMPT
from app.db import conversation_repository, knowledge_repository, staging_repository
from app.db.models import KnowledgeChunk, QaExtractionStaging
from app.db.session import get_session
from app.knowledge_base import vectorization
from app.knowledge_base.documents import chunk_fingerprint
from app.schemas.mining import HistoryQuery, QaExtraction


logger = logging.getLogger(__name__)
_STRIP_QUESTION = re.compile(r"[\s\W_]+", re.UNICODE)
MAX_BATCH_CONVERSATIONS = 20
MAX_BATCH_CHARS = 40_000
MAX_CONVERSATION_CHARS = 20_000


def normalize_question(question: str) -> str:
    """沿用课程规则：转小写、去空白及标点，中文保留；不比较答案。"""
    return _STRIP_QUESTION.sub("", question.strip().lower())


def _render(conversation: dict) -> str:
    return json.dumps(conversation, ensure_ascii=False)


async def extract_qa(conversations: list[dict], model: BaseChatModel) -> QaExtraction:
    """调用结构化模型并校验来源；可独立用于只读 eval，不访问数据库。"""
    chain = KNOWLEDGE_MINING_PROMPT | model.with_structured_output(QaExtraction, method="json_schema")
    response = await chain.ainvoke({"conversations": "\n".join(_render(c) for c in conversations)})
    result = QaExtraction.model_validate(response)
    source_ids = {c["conversation_id"] for c in conversations}
    if any(item.conversation_id not in source_ids for item in result.items):
        raise ValueError("模型返回了不属于本批会话的来源 ID。")
    return result


async def _conversation_batches(query: HistoryQuery, stats: dict) -> AsyncIterator[list[dict]]:
    """分页读取原始消息，筛选有效对话并按会话数与字符数拆批。"""
    start_at, end_at = query.time_bounds()
    after_id = 0
    batch = []
    batch_chars = 0
    while query.limit is None or stats["selected"] < query.limit:
        page_size = MAX_BATCH_CONVERSATIONS
        if query.limit is not None:
            page_size = min(page_size, query.limit - stats["selected"])
        page = await conversation_repository.list_conversation_page(
            start_at=start_at, end_at=end_at, after_id=after_id, limit=page_size,
        )
        if not page:
            break
        after_id = page[-1].id
        stats["selected"] += len(page)
        messages = await conversation_repository.list_messages_for_conversations([row.id for row in page])
        dialogs = defaultdict(list)
        for message in messages:
            if (message.role in {"user", "assistant"} and message.content and message.content.strip()
                    and not message.tool_calls):
                dialogs[message.conversation_id].append({"role": message.role, "content": message.content})
        for row in page:
            turns = dialogs[row.id]
            conversation = {"conversation_id": row.id, "messages": turns}
            length = len(_render(conversation))
            if {turn["role"] for turn in turns} != {"user", "assistant"} or length > MAX_CONVERSATION_CHARS:
                stats["skipped_conversations"].append(row.id)
                continue
            # 分隔符也计入预算；超长会话明确跳过，不静默截断原文。
            if batch and (len(batch) == MAX_BATCH_CONVERSATIONS or batch_chars + 1 + length > MAX_BATCH_CHARS):
                yield batch
                batch = []
                batch_chars = 0
            batch_chars += length + bool(batch)
            batch.append(conversation)
    if batch:
        yield batch


async def _save_batch(conversations: list[dict], model: BaseChatModel, stats: dict) -> None:
    # 先完成模型调用和整批校验，再开启短事务；外部服务耗时不占用写事务。
    extraction = await extract_qa(conversations, model)
    rows = [QaExtractionStaging(
        batch_no=stats["batch_no"], source_ref=f"conv:{item.conversation_id}",
        question=item.question, answer=item.answer,
    ) for item in extraction.items]
    async with get_session() as session:
        await staging_repository.insert_candidates(session, rows)
    # 只统计已成功提交的批次，失败批次不能计为已完成。
    stats["processed"] += len(conversations)
    stats["extracted"] += len(rows)


async def _deduplicate_batch(stats: dict) -> None:
    """所有模型批次完成后，仅对本次 extracted 做课程式问题去重。"""
    async with get_session() as session:
        rows = await staging_repository.list_batch_candidates(session, stats["batch_no"])
        seen = {normalize_question(q) for q in await knowledge_repository.list_all_questions(session)}
        kept, discarded = [], []
        for row in rows:
            key = normalize_question(row.question)
            if not key or key in seen:
                discarded.append(row.id)
            else:
                seen.add(key)
                kept.append(row.id)
        await staging_repository.set_candidate_status(session, kept, "kept")
        await staging_repository.set_candidate_status(session, discarded, "discarded")
    # 状态更新全部提交后再回填数量；事务失败则原候选仍为 extracted。
    stats["kept"], stats["discarded"] = len(kept), len(discarded)


async def extract_history(
    start_date: date | None, end_date: date | None, limit: int | None, model: BaseChatModel,
) -> dict:
    """按指定范围抽取候选；部分失败保留已提交的 extracted，供页面查看。"""
    query = HistoryQuery(start_date=start_date, end_date=end_date, limit=limit)
    stats = {
        "batch_no": f"mine-{uuid4().hex}", "selected": 0, "processed": 0,
        "skipped_conversations": [], "extracted": 0, "kept": 0, "discarded": 0, "warning": None,
    }
    try:
        async for conversations in _conversation_batches(query, stats):
            await _save_batch(conversations, model, stats)
        if stats["extracted"]:
            await _deduplicate_batch(stats)
    except Exception:
        logger.exception("历史对话抽取或去重失败，batch_no=%s", stats["batch_no"])
        if not stats["processed"]:
            raise
        stats["warning"] = "抽取或去重未全部完成，已保存的候选仍为 extracted，尚未进入待审列表；可重新选择范围抽取。"
    return stats


async def _get_kept_candidate(session: AsyncSession, candidate_id: int) -> QaExtractionStaging:
    """取得行锁后判断状态，避免同一候选被并发采纳或弃用两次。"""
    candidate = await staging_repository.get_candidate_for_update(session, candidate_id)
    if candidate is None:
        raise FileNotFoundError("候选问答不存在。")
    if candidate.status != "kept":
        raise ValueError("候选不在待审核状态，可能已经处理过。")
    return candidate


async def approve_candidate(candidate_id: int) -> dict:
    """采纳一条候选，原文与审核状态同时提交，再向量化新增知识块。"""
    async with get_session() as session:
        candidate = await _get_kept_candidate(session, candidate_id)
        # 独立问答直接入库；统一来源名称，复用知识库的查看和删除。
        chunk = KnowledgeChunk(
            category="历史对话", source_file="历史对话", questions=candidate.question, answer=candidate.answer,
            section_path="mined", content_type="mined", is_key_clause=False,
            # 相同来源下的完全重复内容由联合唯一索引兜底。
            fingerprint=chunk_fingerprint("历史对话", candidate.question, candidate.answer),
        )
        await knowledge_repository.insert_chunks(session, [chunk])
        await staging_repository.set_candidate_status(session, [candidate_id], "approved")
        chunk_id = chunk.id
    # 出事务后原文已是 pending、候选已是 approved；外部服务不占用审核行锁。
    result = {"imported": 1, "vectorized": 0, "warning": None}
    try:
        result["vectorized"] = await vectorization.vectorize_chunk_ids([chunk_id])
    except Exception:
        logger.exception("已采纳候选的向量化未完成，candidate_id=%s，chunk_id=%s", candidate_id, chunk_id)
        result["warning"] = "已采纳并入库，但向量化未完成；请使用“向量化待处理块”补跑。"
        # 原文不能撤回；回填后再抛错的情况也应反馈真实 done 数。
        try:
            result["vectorized"] = await knowledge_repository.count_vectorized_chunks_by_ids([chunk_id])
        except (SQLAlchemyError, OSError, TimeoutError):
            logger.exception("无法查询采纳后的向量化完成数，chunk_id=%s", chunk_id)
            result["vectorized"] = None
    return result


async def reject_candidate(candidate_id: int) -> None:
    """只改变候选审核状态，不删除记录、不写正式知识或调用向量服务。"""
    async with get_session() as session:
        await _get_kept_candidate(session, candidate_id)
        await staging_repository.set_candidate_status(session, [candidate_id], "rejected")


async def list_candidates(
    *, status: str | None = None, batch_no: str | None = None, offset: int = 0, limit: int = 20,
) -> dict:
    """读取候选分页；会话生命周期由业务层管理，repository 只查询。"""
    async with get_session() as session:
        return await staging_repository.list_candidates(
            session, status=status, batch_no=batch_no, offset=offset, limit=limit,
        )


async def get_candidate_conversation(candidate_id: int) -> dict:
    """按候选保存的来源读取对话，不改变候选状态或重新抽取。"""
    async with get_session() as session:
        candidate = await staging_repository.get_candidate(session, candidate_id)
        if candidate is None:
            raise FileNotFoundError("候选问答不存在。")
        source = re.fullmatch(r"conv:([1-9][0-9]*)", candidate.source_ref or "")
    if source is None:
        raise FileNotFoundError("候选未保存有效的来源会话。")
    conversation_id = int(source.group(1))
    if await conversation_repository.get_conversation(conversation_id) is None:
        raise FileNotFoundError("来源会话不存在或已删除。")
    messages = await conversation_repository.list_messages(conversation_id)
    # 展示与抽取输入一致的正文，保留原顺序；不将工具调用记录当作客服回复。
    return {"conversation_id": conversation_id, "messages": [
        message for message in messages
        if message.role in {"user", "assistant"} and message.content and message.content.strip()
        and not message.tool_calls
    ]}
