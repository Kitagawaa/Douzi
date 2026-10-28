import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.core.llm import get_chat_model
from app.db import conversation_repository
from app.schemas.chat import ChatRequest
from main import app


class FakeRepository:
    def __init__(self) -> None:
        self.messages: dict[int, list[SimpleNamespace]] = {}
        self.next_message_id = 1

    async def resolve_conversation(self, user_id: str, conversation_id: int | None):
        return SimpleNamespace(id=conversation_id or 9001, user_id=user_id)

    async def list_messages(self, conversation_id: int) -> list[SimpleNamespace]:
        return list(self.messages.get(conversation_id, []))

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str | None,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
    ) -> SimpleNamespace:
        message = SimpleNamespace(
            id=self.next_message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
        )
        self.next_message_id += 1
        self.messages.setdefault(conversation_id, []).append(message)
        return message


@pytest.fixture(autouse=True)
def fake_repository(monkeypatch) -> FakeRepository:
    fake = FakeRepository()
    monkeypatch.setattr(conversation_repository, "resolve_conversation", fake.resolve_conversation)
    monkeypatch.setattr(conversation_repository, "list_messages", fake.list_messages)
    monkeypatch.setattr(conversation_repository, "add_message", fake.add_message)
    return fake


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


def test_chat_request_uses_user_and_optional_conversation_id() -> None:
    first_turn = ChatRequest(user_id="user-1", message="你好")
    continued_turn = ChatRequest(
        user_id="user-1",
        conversation_id=1001,
        message="继续咨询",
    )

    assert first_turn.conversation_id is None
    assert continued_turn.conversation_id == 1001


def test_chat_streams_reply_and_saves_history(fake_repository: FakeRepository) -> None:
    conversation_id = 1001
    app.dependency_overrides[get_chat_model] = FakeChatModel

    try:
        response = TestClient(app).post(
            "/api/chat",
            json={
                "user_id": "test-user",
                "conversation_id": conversation_id,
                "message": "你好",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert read_events(response.text) == [
        {"event": "conversation", "conversation_id": conversation_id},
        {"event": "delta", "text": "你好，我是豆子客服。"},
        {"event": "done"},
    ]
    assert [(message.role, message.content) for message in fake_repository.messages[conversation_id]] == [
        ("user", "你好"),
        ("assistant", "你好，我是豆子客服。"),
    ]


def test_chat_sends_previous_history_with_second_request(fake_repository: FakeRepository) -> None:
    conversation_id = 1002
    model = RecordingChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model

    try:
        client = TestClient(app)
        client.post(
            "/api/chat",
            json={"user_id": "test-user", "conversation_id": conversation_id, "message": "第一问"},
        )
        client.post(
            "/api/chat",
            json={"user_id": "test-user", "conversation_id": conversation_id, "message": "第二问"},
        )
    finally:
        app.dependency_overrides.clear()

    assert [message.content for message in model.calls[1][1:]] == [
        "第一问",
        "第一轮回答",
        "第二问",
    ]


def test_chat_rejects_empty_message() -> None:
    response = TestClient(app).post(
        "/api/chat",
        json={"user_id": "test-user", "conversation_id": None, "message": ""},
    )

    assert response.status_code == 422


def read_events(text: str) -> list[dict]:
    return [json.loads(frame.removeprefix("data: "))
            for frame in text.split("\n\n") if frame]


def test_chat_api_delegates_business_flow_to_service(monkeypatch) -> None:
    async def stream_chat(**kwargs):
        yield {"event": "conversation", "conversation_id": 7001}
        yield {"event": "delta", "text": "service response"}
        yield {"event": "done"}

    monkeypatch.setattr("app.api.chat.stream_chat", stream_chat, raising=False)
    app.dependency_overrides[get_chat_model] = FakeChatModel
    try:
        response = TestClient(app).post("/api/chat", json={
            "user_id": "test-user",
            "conversation_id": None,
            "message": "你好",
        })
    finally:
        app.dependency_overrides.clear()

    assert read_events(response.text) == [
        {"event": "conversation", "conversation_id": 7001},
        {"event": "delta", "text": "service response"},
        {"event": "done"},
    ]


class ToolChatModel(FakeChatModel):
    async def ainvoke(self, messages: list) -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "query_logistics", "args": {"order_id": "1001"},
            "id": "call_chat_1", "type": "tool_call",
        }])

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="订单 1001 正在运输中，")
        yield AIMessageChunk(content="目前位于上海转运中心。")


def test_chat_emits_tool_events_and_saves_complete_tool_trace(fake_repository: FakeRepository) -> None:
    conversation_id = 1003
    app.dependency_overrides[get_chat_model] = ToolChatModel
    try:
        response = TestClient(app).post("/api/chat", json={
            "user_id": "test-user",
            "conversation_id": conversation_id,
            "message": "订单 1001 的物流到哪了？",
        })
        assert response.status_code == 200
        assert read_events(response.text) == [
            {"event": "conversation", "conversation_id": conversation_id},
            {"event": "tool", "name": "query_logistics", "label": "查询物流"},
            {"event": "delta", "text": "订单 1001 正在运输中，"},
            {"event": "delta", "text": "目前位于上海转运中心。"},
            {"event": "done"},
        ]
        rows = fake_repository.messages[conversation_id]
        assert [message.role for message in rows] == [
            "user", "assistant", "tool", "assistant",
        ]
        assert rows[1].content is None
        assert rows[1].tool_calls == [{
            "name": "query_logistics",
            "args": {"order_id": "1001"},
            "id": "call_chat_1",
            "type": "tool_call",
        }]
        assert rows[2].tool_call_id == "call_chat_1"
        assert "上海转运中心" in rows[2].content
        assert rows[3].content == "订单 1001 正在运输中，目前位于上海转运中心。"
    finally:
        app.dependency_overrides.clear()


def test_chat_history_ignores_saved_tool_trace(fake_repository: FakeRepository) -> None:
    conversation_id = 1005
    fake_repository.messages[conversation_id] = [
        SimpleNamespace(role="user", content="查询订单", tool_calls=None),
        SimpleNamespace(role="assistant", content=None, tool_calls=[{"id": "call-1"}]),
        SimpleNamespace(role="tool", content="工具原始结果", tool_calls=None),
        SimpleNamespace(role="assistant", content="订单已经发货", tool_calls=None),
    ]
    model = RecordingChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model
    try:
        TestClient(app).post("/api/chat", json={
            "user_id": "test-user",
            "conversation_id": conversation_id,
            "message": "继续查询",
        })
    finally:
        app.dependency_overrides.clear()

    assert [message.content for message in model.calls[0][1:]] == [
        "查询订单",
        "订单已经发货",
        "继续查询",
    ]


class FailingSelectionModel(FakeChatModel):
    async def ainvoke(self, messages: list) -> AIMessage:
        raise RuntimeError("selection failed")


class FailingFinalModel(ToolChatModel):
    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        yield AIMessageChunk(content="部分回答")
        raise RuntimeError("stream failed")


@pytest.mark.parametrize("model", [FailingSelectionModel, FailingFinalModel])
def test_chat_failure_saves_user_but_not_incomplete_answer(
    model,
    fake_repository: FakeRepository,
) -> None:
    conversation_id = 1004
    fake_repository.messages[conversation_id] = [
        SimpleNamespace(role="user", content="之前的问题", tool_calls=None),
        SimpleNamespace(role="assistant", content="之前的回答", tool_calls=None),
    ]
    app.dependency_overrides[get_chat_model] = model
    try:
        response = TestClient(app).post("/api/chat", json={
            "user_id": "test-user",
            "conversation_id": conversation_id,
            "message": "订单 1001 的物流到哪了？",
        })
        assert 'event: error\ndata: {"message": "模型调用失败，请稍后重试。"}\n\n' in response.text
        assert '"event": "done"' not in response.text
        assert "[DONE]" not in response.text
        rows = fake_repository.messages[conversation_id]
        expected_roles = ["user", "assistant", "user"]
        if model is FailingFinalModel:
            expected_roles.extend(["assistant", "tool"])
        assert [message.role for message in rows] == expected_roles
        if model is FailingFinalModel:
            assert rows[-2].tool_calls[0]["id"] == "call_chat_1"
            assert rows[-1].tool_call_id == "call_chat_1"
    finally:
        app.dependency_overrides.clear()


def test_chat_saves_numbered_snapshot_and_streams_matching_sources(monkeypatch, fake_repository):
    from unittest.mock import AsyncMock
    from app.knowledge_base import retrieval

    hits = [{"id": 12, "source_file": "配送.md", "section_path": "配送 / 运费",
             "questions": "运费怎么算？", "answer": "满99元包邮。"}]
    monkeypatch.setattr(retrieval, "search_knowledge", AsyncMock(return_value=hits))

    class FaqChatModel(FakeChatModel):
        async def ainvoke(self, messages):
            return AIMessage(content="", tool_calls=[{
                "name": "query_faq", "args": {"keyword": "运费怎么算？"},
                "id": "faq-chat", "type": "tool_call",
            }])

        async def astream(self, messages):
            self.evidence = json.loads(messages[-1].content)
            # 最终生成前，编号后的工具原文已保存。
            stored = fake_repository.messages[1010][-1]
            assert stored.role == "tool"
            assert stored.tool_call_id == "faq-chat"
            assert json.loads(stored.content) == self.evidence
            yield AIMessageChunk(content="满99元包邮。[1]")

    model = FaqChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model
    try:
        response = TestClient(app).post("/api/chat", json={
            "user_id": "test-user", "conversation_id": 1010, "message": "运费怎么算？",
        })
    finally:
        app.dependency_overrides.clear()
    events = read_events(response.text)
    assert [e["event"] for e in events] == ["conversation", "tool", "citations", "delta", "done"]
    assert events[2]["items"] == model.evidence["hits"] == [{
        "n": 1, "chunk_id": 12, "source_file": "配送.md", "section_path": "配送 / 运费",
        "question": "运费怎么算？", "answer": "满99元包邮。",
    }]
    # 后续知识变化不影响本次发送、保存的来源快照。
    hits[0]["answer"] = "已修改"
    rows = fake_repository.messages[1010]
    assert json.loads(rows[-2].content)["hits"][0]["answer"] == "满99元包邮。"
    assert rows[-1].content == "满99元包邮。[1]"
