"""查看归并的问题证据，审核后将核准答案写入知识库。"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import get_chat_model
from app.db import knowledge_repository
from app.db.models import KnowledgeChunk, LowConfidenceQuestion, ReviewQueue
from app.db.session import get_session
from app.knowledge_base import milvus_client, vectorization
from app.knowledge_base.documents import chunk_fingerprint
from app.services.review_queue import process_pending

router = APIRouter(prefix="/api/kb/reviews", tags=["knowledge-reviews"])
logger = logging.getLogger(__name__)
SOURCE = "问题审核"
ReviewId = Annotated[int, Path(gt=0, le=2**63 - 1)]


class Approval(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    answer: str = Field(min_length=1, pattern=r"^[^\x00]+$")


def _summary(item: ReviewQueue) -> dict:
    return {
        "id": item.id,
        "question": item.normalized_question,
        "ai_suggested_answer": item.ai_suggested_answer,
        "occurrence_count": item.occurrence_count,
        "review_status": item.review_status,
    }


async def _pending(session: AsyncSession, review_id: int) -> ReviewQueue:
    # 锁定记录，防止同一问题被重复通过或驳回。
    item = await session.get(ReviewQueue, review_id, with_for_update=True)
    if item is None:
        raise HTTPException(status_code=404, detail="待审问题不存在。")
    if item.review_status != "待审":
        raise HTTPException(status_code=409, detail="该问题已处理，请刷新。")
    return item


@router.get("")
async def list_reviews() -> list[dict]:
    async with get_session() as session:
        items = await session.scalars(select(ReviewQueue).order_by(
            ReviewQueue.occurrence_count.desc(), ReviewQueue.id.desc(),
        ))
        return [_summary(item) for item in items]


@router.get("/pending-count")
async def pending_count() -> dict[str, int]:
    """统计还没归并到审核队列的问题。"""
    async with get_session() as session:
        pending = await session.scalar(select(func.count()).select_from(LowConfidenceQuestion).where(
            LowConfidenceQuestion.matched_review_id.is_(None),
        ))
        return {"pending": pending}


@router.post("/process")
async def process_questions(
    offset: int = Query(default=0, ge=0, le=2**63 - 1), model: BaseChatModel = Depends(get_chat_model),
) -> dict[str, int]:
    """整理一小批问题，减少页面等待时间。"""
    return await process_pending(model, limit=10, offset=offset)


@router.get("/{review_id}")
async def review_detail(review_id: ReviewId) -> dict:
    async with get_session() as session:
        item = await session.get(ReviewQueue, review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="待审问题不存在。")
        originals = await session.execute(select(
            LowConfidenceQuestion.id, LowConfidenceQuestion.raw_question, LowConfidenceQuestion.source,
            LowConfidenceQuestion.retrieved_chunks,
        ).where(LowConfidenceQuestion.matched_review_id == review_id).order_by(LowConfidenceQuestion.id))
        return {
            **_summary(item), "approved_answer": item.approved_answer,
            "originals": [dict(row) for row in originals.mappings()],
        }


@router.post("/{review_id}/approve")
async def approve_review(review_id: ReviewId, body: Approval) -> dict:
    try:
        async with get_session() as session:
            item = await _pending(session, review_id)
            question = item.normalized_question
            try:
                milvus_client.build_search_text(SOURCE, question, body.answer)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            chunk = KnowledgeChunk(
                category=SOURCE, source_file=SOURCE, section_path=SOURCE, content_type="faq",
                questions=question, answer=body.answer,
                fingerprint=chunk_fingerprint(SOURCE, question, body.answer),
            )
            await knowledge_repository.insert_chunks(session, [chunk])
            item.approved_answer = body.answer
            item.review_status = "通过"
            chunk_id = chunk.id
    except IntegrityError as exc:
        if getattr(exc.orig.__cause__, "constraint_name", None) == "uq_knowledge_chunks_source_file_fingerprint":
            raise HTTPException(status_code=409, detail="相同知识已存在，无需重复采纳。") from exc
        raise

    # 原文提交后才向量化，故障时可用原有入口补跑。
    vectorized = 0
    try:
        vectorized = await vectorization.vectorize_chunk_ids([chunk_id])
        if not vectorized:
            vectorized = await knowledge_repository.count_vectorized_chunks_by_ids([chunk_id])
    except Exception:
        logger.exception("审核通过后的向量化未完成，review_id=%s，chunk_id=%s", review_id, chunk_id)
    return {
        "chunk_id": chunk_id, "vectorized": vectorized,
        "warning": None if vectorized else "已通过并入库。请在知识库使用「向量化待处理块」补跑。",
    }


@router.post("/{review_id}/reject", status_code=204)
async def reject_review(review_id: ReviewId) -> Response:
    async with get_session() as session:
        item = await _pending(session, review_id)
        item.review_status = "驳回"
    return Response(status_code=204)
