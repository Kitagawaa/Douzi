import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.core.agent import stream_agent_reply
from app.core.llm import get_chat_model
from app.core.memory import SessionStore, trim_history
from app.core.prompts import CUSTOMER_SERVICE_PROMPT
from app.schemas.chat import ChatRequest


router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)
store = SessionStore()


@router.post("/chat")
async def chat(
    req: ChatRequest,
    model: BaseChatModel = Depends(get_chat_model),
) -> StreamingResponse:
    """流式返回带有会话历史的客服回答。"""
    history = [
        *store.get(req.session_id),
        HumanMessage(req.message),
    ]
    history = trim_history(history)
    messages = CUSTOMER_SERVICE_PROMPT.format_messages(history=history)

    async def event_stream() -> AsyncIterator[str]:
        answer_parts: list[str] = []

        try:
            async for event in stream_agent_reply(model, messages):
                if event["event"] == "delta":
                    answer_parts.append(event["text"])
                elif event["event"] == "done":
                    # 在通知客户端完成之前保存本轮，工具过程消息不进入历史。
                    store.append(req.session_id, HumanMessage(req.message))
                    store.append(req.session_id, AIMessage("".join(answer_parts)))

                data = json.dumps(event, ensure_ascii=False)
                yield f"data: {data}\n\n"
                if event["event"] == "done":
                    return
        except Exception:
            logger.exception("模型调用失败")
            data = json.dumps(
                {"message": "模型调用失败，请稍后重试。"},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {data}\n\n"
            return

    return StreamingResponse(event_stream(), media_type="text/event-stream")
