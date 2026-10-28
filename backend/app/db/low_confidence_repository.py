"""低置信度问题池的数据写入。"""

from app.db.models import LowConfidenceQuestion
from app.db.session import get_session


async def add_question(
    *, conversation_id: int | None, raw_question: str, reason: str,
    top_score: float | None, threshold: float, retrieved_chunks: list[dict],
) -> None:
    """按事件保存用户原话与证据快照；独立事务提交，失败回滚并向调用方抛出异常。"""
    async with get_session() as session:
        session.add(LowConfidenceQuestion(
            conversation_id=conversation_id,
            raw_question=raw_question,
            source="retrieval_low_conf",
            reason=reason,
            top_score=top_score,
            threshold=threshold,
            retrieved_chunks=retrieved_chunks,
        ))
