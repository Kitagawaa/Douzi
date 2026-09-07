import logging

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.runnables import Runnable

from app.core.llm import create_chat_model
from app.core.prompts import AFTER_SALES_EXTRACT_PROMPT
from app.schemas.extract import AfterSalesTicket, ExtractRequest


router = APIRouter(prefix="/api", tags=["extract"])
logger = logging.getLogger(__name__)


def get_extractor() -> Runnable:
    """组装售后信息提取管道。"""
    model = create_chat_model()
    structured_model = model.with_structured_output(
        AfterSalesTicket,
        method="json_schema",
    )
    return AFTER_SALES_EXTRACT_PROMPT | structured_model


@router.post("/extract", response_model=AfterSalesTicket)
async def extract(
    req: ExtractRequest,
    extractor: Runnable = Depends(get_extractor),
) -> AfterSalesTicket:
    """从用户的售后描述中提取结构化信息。"""
    try:
        return await extractor.ainvoke({"text": req.text})
    except Exception as exc:
        logger.exception("信息提取失败")
        raise HTTPException(
            status_code=502,
            detail="信息提取失败，请稍后重试。",
        ) from exc
