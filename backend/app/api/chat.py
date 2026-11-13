import json
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import Response, StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.llm import get_chat_model
from app.db import conversation_repository, low_confidence_repository
from app.schemas.chat import ChatRequest, ConversationMessage, ConversationPreview, FeedbackRequest, ResumeRequest
from app.services.chat import ChatStateError, stream_chat, stream_resume


router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)


@router.get("/conversations", response_model=list[ConversationPreview])
async def conversations(user_id: Annotated[str, Query(min_length=1, max_length=64)]):
    """返回当前用户的会话列表和首问预览。"""
    return await conversation_repository.list_conversation_previews(user_id)


@router.get("/conversations/{conversation_id}/messages", response_model=list[ConversationMessage])
async def conversation_messages(
    conversation_id: Annotated[int, Path(gt=0)],
    user_id: Annotated[str, Query(min_length=1, max_length=64)],
):
    """核对会话归属后返回聊天原文。"""
    conversation = await conversation_repository.get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise HTTPException(status_code=404, detail="会话不存在。")
    return await conversation_repository.list_visible_messages(conversation_id)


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


@router.post("/chat/feedback", status_code=204)
async def submit_feedback(req: FeedbackRequest) -> Response:
    """将被点踩答复对应的用户原话和召回快照写入问题池。"""
    pair = await conversation_repository.get_answer_for_feedback(req.user_id, req.message_id)
    if pair is None:
        raise HTTPException(status_code=404, detail="找不到可反馈的答复。")
    answer, question = pair
    chunks = answer.reply_context["retrieved_chunks"] if answer.reply_context is not None else None
    reason = "用户反馈未解决"
    if answer.reply_context is None:
        reason += "（历史回复缺少召回快照）"
    await low_confidence_repository.add_question(
        conversation_id=answer.conversation_id, raw_question=question.content,
        source="user_feedback", reason=reason, answer_message_id=answer.id,
        top_score=chunks[0]["score"] if chunks else None, threshold=None, retrieved_chunks=chunks,
    )
    return Response(status_code=204)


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
