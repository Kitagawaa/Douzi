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


class RecordingChatModel:
    def __init__(self) -> None:
        self.calls: list[list] = []
        self.responses = ["第一轮回答", "第二轮回答"]

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        self.calls.append(messages)
        yield AIMessageChunk(content=self.responses[len(self.calls) - 1])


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


def test_chat_sends_previous_history_with_second_request() -> None:
    session_id = "two-turn-session"
    store.clear(session_id)
    model = RecordingChatModel()
    app.dependency_overrides[create_chat_model] = lambda: model

    try:
        client = TestClient(app)
        client.post(
            "/api/chat",
            json={"session_id": session_id, "message": "第一问"},
        )
        client.post(
            "/api/chat",
            json={"session_id": session_id, "message": "第二问"},
        )
    finally:
        app.dependency_overrides.clear()
        store.clear(session_id)

    assert [message.content for message in model.calls[1][1:]] == [
        "第一问",
        "第一轮回答",
        "第二问",
    ]


def test_chat_rejects_empty_message() -> None:
    response = TestClient(app).post(
        "/api/chat",
        json={"session_id": "empty-message-session", "message": ""},
    )

    assert response.status_code == 422
