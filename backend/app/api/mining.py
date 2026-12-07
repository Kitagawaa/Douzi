"""对话知识接口：参数交给 schema，流程交给业务层，只转换 HTTP 结果。"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.core.llm import get_chat_model
from app.knowledge_base import mining
from app.schemas.mining import (
    ApprovalResult, CandidateList, CandidateStatus, ExtractionResult, HistoryQuery, SourceConversationRead,
)


router = APIRouter(prefix="/api/kb/mining", tags=["knowledge-mining"])
logger = logging.getLogger(__name__)


@router.post("/extract", response_model=ExtractionResult)
async def extract_history(req: HistoryQuery, model: BaseChatModel = Depends(get_chat_model)) -> dict:
    """等待本次分批抽取完成；已保存的部分结果及警告由业务层返回。"""
    try:
        return await mining.extract_history(req.start_date, req.end_date, req.limit, model)
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.exception("历史对话抽取时数据库或服务不可用")
        raise HTTPException(status_code=503, detail="历史对话抽取失败，请检查数据库和模型服务后重试。") from exc
    except Exception as exc:
        logger.exception("历史对话抽取失败")
        raise HTTPException(status_code=502, detail="历史对话抽取失败，请检查模型服务及输出后重试。") from exc


@router.get("/staging", response_model=CandidateList)
async def list_candidates(
    status: CandidateStatus | None = None,
    batch_no: str | None = Query(default=None, min_length=1, max_length=64),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict:
    """按状态、批次查询保存的候选，不触发模型或重新查重。"""
    try:
        return await mining.list_candidates(status=status, batch_no=batch_no, offset=offset, limit=limit)
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.exception("读取候选问答失败")
        raise HTTPException(status_code=503, detail="无法读取候选问答，请检查 PostgreSQL 服务。") from exc


@router.post("/staging/{candidate_id}/approve", response_model=ApprovalResult)
async def approve_candidate(candidate_id: int = Path(gt=0)) -> dict:
    """采纳并向量化；原文提交后的向量化失败以结果警告反馈。"""
    try:
        return await mining.approve_candidate(candidate_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        if isinstance(exc, IntegrityError):
            # asyncpg 原始错误保存在包装异常的 cause 中；只识别知识指纹的唯一冲突。
            cause = exc.orig.__cause__
            if (getattr(cause, "sqlstate", None) == "23505"
                    and getattr(cause, "constraint_name", None) == "uq_knowledge_chunks_source_file_fingerprint"):
                raise HTTPException(status_code=409, detail="相同知识已存在，无需重复采纳。") from exc
        logger.exception("采纳候选问答失败")
        raise HTTPException(status_code=503, detail="采纳失败，请检查 PostgreSQL 服务后刷新候选状态。") from exc


@router.post("/staging/{candidate_id}/reject", status_code=204)
async def reject_candidate(candidate_id: int = Path(gt=0)) -> Response:
    """只弃用待审核候选，不删除原记录。"""
    try:
        await mining.reject_candidate(candidate_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.exception("弃用候选问答失败")
        raise HTTPException(status_code=503, detail="弃用失败，请检查 PostgreSQL 服务后刷新候选状态。") from exc
    return Response(status_code=204)


@router.get("/staging/{candidate_id}/conversation", response_model=SourceConversationRead)
async def get_candidate_conversation(candidate_id: int = Path(gt=0)) -> dict:
    """候选定位来源由业务层处理，接口只转换查询错误。"""
    try:
        return await mining.get_candidate_conversation(candidate_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.exception("读取候选来源会话失败")
        raise HTTPException(status_code=503, detail="无法读取来源会话，请检查 PostgreSQL 服务。") from exc
