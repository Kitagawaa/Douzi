import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.core.llm import create_chat_model
from app.core.memory import SessionStore, trim_history
from app.core.prompts import CUSTOMER_SERVICE_PROMPT
from app.schemas.chat import ChatRequest


router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)
store = SessionStore()


@router.post("/chat")
async def chat(
    req: ChatRequest,
    model: BaseChatModel = Depends(create_chat_model),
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
            # 向模型发送消息，并以流式的方式接收模型的回复
            async for chunk in model.astream(messages):
                # 接收模型返回的一段一段 chunk 并赋值给 text
                if text := chunk.text:
                    # 把每个 text 追加 answer_parts 的列表中
                    answer_parts.append(text)
                    # 把 Python 字典转换成 JSON 字符串
                    data = json.dumps({"delta": text}, ensure_ascii=False)
                    # 把当前 JSON 包装成 SSE 帧并交给 FastAPI。
                    yield f"data: {data}\n\n"
        except Exception:
            logger.exception("模型调用失败")
            data = json.dumps(
                {"message": "模型调用失败，请稍后重试。"},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {data}\n\n"
            return

        store.append(req.session_id, HumanMessage(req.message))
        store.append(req.session_id, AIMessage("".join(answer_parts)))
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
