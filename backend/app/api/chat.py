import json
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.llm import get_chat_model
from app.schemas.chat import ChatRequest, ResumeRequest
from app.services.chat import ChatStateError, stream_chat, stream_resume


router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("/chat")
async def chat(
    req: ChatRequest,
    model: BaseChatModel = Depends(get_chat_model),
) -> StreamingResponse:
    """通过 SSE 返回客服聊天事件。"""
    return _stream_response(stream_chat(
        user_id=req.user_id, conversation_id=req.conversation_id, message=req.message, model=model,
    ))


@router.post("/chat/resume")
async def resume_chat(req: ResumeRequest, model: BaseChatModel = Depends(get_chat_model)):
    return _stream_response(stream_resume(**req.model_dump(), model=model))


def _stream_response(events):
    """聊天与恢复共用事件输出，将选单错误和模型服务错误分别展示。"""
    async def event_stream() -> AsyncIterator[str]:
        try:
            async with aclosing(events):
                async for event in events:
                    data = json.dumps(event, ensure_ascii=False)
                    yield f"data: {data}\n\n"
        except (ChatStateError, PermissionError) as exc:
            data = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {data}\n\n"
        except Exception:
            logger.exception("聊天处理失败")
            data = json.dumps(
                {"message": "模型调用失败，请稍后重试。"},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {data}\n\n"
            return

    return StreamingResponse(event_stream(), media_type="text/event-stream")
