"""低置信度问题池的数据写入。"""

from sqlalchemy.dialects.postgresql import insert

from app.db.models import LowConfidenceQuestion
from app.db.session import get_session


async def add_question(
    *, conversation_id: int | None, raw_question: str, reason: str,
    top_score: float | None, threshold: float | None, retrieved_chunks: list[dict] | None,
    source: str = "retrieval_low_conf", answer_message_id: int | None = None,
) -> None:
    """按事件保存用户原话与证据快照；独立事务提交，失败回滚并向调用方抛出异常。"""
    statement = insert(LowConfidenceQuestion).values(
        conversation_id=conversation_id, raw_question=raw_question, source=source, reason=reason,
        top_score=top_score, threshold=threshold, retrieved_chunks=retrieved_chunks,
        answer_message_id=answer_message_id,
    ).on_conflict_do_nothing(index_elements=[LowConfidenceQuestion.answer_message_id])
    async with get_session() as session:
        await session.execute(statement)
