"""候选问答的数据库读写，不负责内容去重或审核决策。"""

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import QaExtractionStaging


async def insert_candidates(
    session: AsyncSession, rows: list[QaExtractionStaging],
) -> list[QaExtractionStaging]:
    """写入候选并取得 ID；事务由业务层提交或回滚，重复问答也可暂存。"""
    session.add_all(rows)
    await session.flush()
    return rows


async def list_candidates(
    session: AsyncSession, *, status: str | None = None, batch_no: str | None = None,
    offset: int = 0, limit: int = 20,
) -> dict:
    """按状态和批次分页，返回筛选后的总数及最新候选。"""
    conditions = []
    if status is not None:
        conditions.append(QaExtractionStaging.status == status)
    if batch_no is not None:
        conditions.append(QaExtractionStaging.batch_no == batch_no)
    total = await session.scalar(select(func.count()).select_from(QaExtractionStaging).where(*conditions))
    rows = await session.scalars(select(QaExtractionStaging).where(*conditions).order_by(
        QaExtractionStaging.id.desc(),
    ).offset(offset).limit(limit))
    return {"items": list(rows), "total": total}


async def get_candidate_for_update(
    session: AsyncSession, candidate_id: int,
) -> QaExtractionStaging | None:
    """锁定一条候选直到事务结束；是否允许审核由业务层判断。"""
    # 取锁时刷新已有 ORM 缓存，避免审核时仍读到其他事务更新前的状态。
    return await session.get(QaExtractionStaging, candidate_id, with_for_update=True, populate_existing=True)


async def list_batch_candidates(session: AsyncSession, batch_no: str) -> list[QaExtractionStaging]:
    """仅取本次请求中尚未查重的候选，先抽出的优先保留。"""
    return list(await session.scalars(select(QaExtractionStaging).where(
        QaExtractionStaging.batch_no == batch_no, QaExtractionStaging.status == "extracted",
    ).order_by(QaExtractionStaging.id)))


async def set_candidate_status(session: AsyncSession, candidate_ids: list[int], status: str) -> None:
    """更新指定记录的状态，不自行判断状态流转或提交事务。"""
    if candidate_ids:
        await session.execute(update(QaExtractionStaging).where(
            QaExtractionStaging.id.in_(candidate_ids),
        ).values(status=status))


async def get_candidate(session: AsyncSession, candidate_id: int) -> QaExtractionStaging | None:
    """只读取得候选；查看来源不需要审核时的行锁。"""
    return await session.get(QaExtractionStaging, candidate_id)
