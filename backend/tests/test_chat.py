import json
from collections.abc import AsyncIterator

import pytest

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.api.chat import store
from app.core.llm import get_chat_model
from main import app


class FakeChatModel:
    def bind_tools(self, tools: list, **kwargs: object):
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        return AIMessage(content="你好，我是豆子客服。")

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="你好")
        yield AIMessageChunk(content="，我是豆子客服。")


class RecordingChatModel(FakeChatModel):
    def __init__(self) -> None:
        self.calls: list[list] = []
        self.responses = ["第一轮回答", "第二轮回答"]

    async def ainvoke(self, messages: list) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(content=self.responses[len(self.calls) - 1])


def test_chat_streams_reply_and_saves_history() -> None:
    session_id = "test-session"
    store.clear(session_id)
    app.dependency_overrides[get_chat_model] = FakeChatModel

    try:
        response = TestClient(app).post(
            "/api/chat",
            json={"session_id": session_id, "message": "你好"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert read_events(response.text) == [
        {"event": "delta", "text": "你好，我是豆子客服。"},
        {"event": "done"},
    ]
    assert store.get(session_id) == [
        HumanMessage("你好"),
        AIMessage("你好，我是豆子客服。"),
    ]


def test_chat_sends_previous_history_with_second_request() -> None:
    session_id = "two-turn-session"
    store.clear(session_id)
    model = RecordingChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model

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


def read_events(text: str) -> list[dict]:
    return [json.loads(frame.removeprefix("data: "))
            for frame in text.split("\n\n") if frame]


class ToolChatModel(FakeChatModel):
    async def ainvoke(self, messages: list) -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "query_logistics", "args": {"order_id": "1001"},
            "id": "call_chat_1", "type": "tool_call",
        }])

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="订单 1001 正在运输中，")
        yield AIMessageChunk(content="目前位于上海转运中心。")


def test_chat_emits_tool_events_and_saves_only_final_answer() -> None:
    session_id = "tool-session"
    store.clear(session_id)
    app.dependency_overrides[get_chat_model] = ToolChatModel
    try:
        response = TestClient(app).post("/api/chat", json={
            "session_id": session_id, "message": "订单 1001 的物流到哪了？",
        })
        assert response.status_code == 200
        assert read_events(response.text) == [
            {"event": "tool", "name": "query_logistics", "label": "查询物流"},
            {"event": "delta", "text": "订单 1001 正在运输中，"},
            {"event": "delta", "text": "目前位于上海转运中心。"},
            {"event": "done"},
        ]
        assert store.get(session_id) == [
            HumanMessage("订单 1001 的物流到哪了？"),
            AIMessage("订单 1001 正在运输中，目前位于上海转运中心。"),
        ]
    finally:
        app.dependency_overrides.clear()
        store.clear(session_id)


class FailingSelectionModel(FakeChatModel):
    async def ainvoke(self, messages: list) -> AIMessage:
        raise RuntimeError("selection failed")


class FailingFinalModel(ToolChatModel):
    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="部分回答")
        raise RuntimeError("stream failed")


@pytest.mark.parametrize("model", [FailingSelectionModel, FailingFinalModel])
def test_chat_failure_emits_error_without_saving_incomplete_turn(model) -> None:
    session_id = "failed-session"
    store.clear(session_id)
    store.append(session_id, HumanMessage("之前的问题"))
    store.append(session_id, AIMessage("之前的回答"))
    previous = list(store.get(session_id))
    app.dependency_overrides[get_chat_model] = model
    try:
        response = TestClient(app).post("/api/chat", json={
            "session_id": session_id, "message": "订单 1001 的物流到哪了？",
        })
        assert 'event: error\ndata: {"message": "模型调用失败，请稍后重试。"}\n\n' in response.text
        assert '"event": "done"' not in response.text
        assert "[DONE]" not in response.text
        assert store.get(session_id) == previous
    finally:
        app.dependency_overrides.clear()
        store.clear(session_id)
