from collections.abc import AsyncIterator

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.api.chat import store
from app.core.llm import create_chat_model
from main import app


class FakeChatModel:
    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="你好")
        yield AIMessageChunk(content="，我是豆子客服。")


def test_chat_streams_reply_and_saves_history() -> None:
    session_id = "test-session"
    store.clear(session_id)
    app.dependency_overrides[create_chat_model] = FakeChatModel

    try:
        response = TestClient(app).post(
            "/api/chat",
            json={"session_id": session_id, "message": "你好"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert 'data: {"delta": "你好"}' in response.text
    assert 'data: {"delta": "，我是豆子客服。"}' in response.text
    assert "data: [DONE]" in response.text
    assert store.get(session_id) == [
        HumanMessage("你好"),
        AIMessage("你好，我是豆子客服。"),
    ]
