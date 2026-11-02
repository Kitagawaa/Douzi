import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.llm import get_chat_model
from app.db import conversation_repository, low_confidence_repository
from app.knowledge_base import retrieval
from app.schemas.chat import ChatRequest
from app.services.chat import stream_chat
from app.services import chat as chat_service
from app.graph.build import build_graph
from langgraph.checkpoint.memory import InMemorySaver
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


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
    monkeypatch.setattr(chat_service, "checkpointer", InMemorySaver(serde=chat_service.checkpointer.serde), raising=False)
    fake = FakeRepository()
    monkeypatch.setattr(conversation_repository, "resolve_conversation", fake.resolve_conversation)
    monkeypatch.setattr(conversation_repository, "list_messages", fake.list_messages)
    monkeypatch.setattr(conversation_repository, "add_message", fake.add_message)
    return fake


@pytest.fixture
async def chat_client(graph_model):
    app.dependency_overrides[get_chat_model] = lambda: graph_model
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def read_events(text):
    return [json.loads(frame.removeprefix("data: "))
            for frame in text.split("\n\n") if frame and not frame.startswith("event: error")]


def reply_responses(graph_responses, text="请提供订单号。", **reply):
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"content": text, **reply},
    ]


def tool_call(name="query_logistics", args=None, call_id="call-1"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(args if args is not None else {"tracking_no": "SF635299210266"}),
    }}


def test_chat_request_uses_user_and_optional_conversation_id():
    assert ChatRequest(user_id="user-1", message="你好").conversation_id is None
    assert ChatRequest(user_id="user-1", conversation_id=1001, message="继续").conversation_id == 1001


@pytest.mark.anyio
async def test_chat_streams_reply_and_saves_history(chat_client, graph_responses, fake_repository):
    reply_responses(graph_responses, "请提供订单号。", chunks=["请提供", "订单号。"])
    response = await chat_client.post("/api/chat", json={"user_id": "u", "conversation_id": 1001, "message": "查订单"})
    assert response.status_code == 200
    assert read_events(response.text) == [
        {"event": "conversation", "conversation_id": 1001},
        {"event": "delta", "text": "请提供"}, {"event": "delta", "text": "订单号。"}, {"event": "done"},
    ]
    rows = fake_repository.messages[1001]
    assert [(r.role, r.content) for r in rows] == [("user", "查订单"), ("assistant", "请提供订单号。")]
    final_messages = graph_responses["requests"][-1]["messages"]
    assert [m["content"] for m in final_messages if m["role"] == "user"] == ["查订单"]


@pytest.mark.anyio
async def test_chat_sends_previous_history_and_ignores_tool_trace(chat_client, graph_responses, fake_repository):
    fake_repository.messages[1002] = [
        SimpleNamespace(role="user", content="查询订单", tool_calls=None),
        SimpleNamespace(role="assistant", content=None, tool_calls=[{"id": "old-call"}]),
        SimpleNamespace(role="tool", content="工具原始结果", tool_calls=None),
        SimpleNamespace(role="assistant", content="订单已经发货", tool_calls=None),
    ]
    reply_responses(graph_responses, "第一轮回答")
    await chat_client.post("/api/chat", json={"user_id": "u", "conversation_id": 1002, "message": "第一问"})
    reply_responses(graph_responses, "第二轮回答")
    await chat_client.post("/api/chat", json={"user_id": "u", "conversation_id": 1002, "message": "第二问"})
    messages = graph_responses["requests"][-1]["messages"]
    assert [m["content"] for m in messages[1:]] == ["查询订单", "订单已经发货", "第一问", "第一轮回答", "第二问"]
    assert len(fake_repository.messages[1002]) == 8


@pytest.mark.anyio
async def test_chat_rejects_empty_message(chat_client):
    assert (await chat_client.post("/api/chat", json={"user_id": "u", "message": ""})).status_code == 422


@pytest.mark.anyio
async def test_chat_api_delegates_business_flow_to_service(monkeypatch, chat_client):
    async def service(**kwargs):
        yield {"event": "conversation", "conversation_id": 7001}
        yield {"event": "delta", "text": "service response"}
        yield {"event": "done"}
    monkeypatch.setattr("app.api.chat.stream_chat", service)
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "你好"})
    assert read_events(response.text)[1] == {"event": "delta", "text": "service response"}


@pytest.mark.anyio
async def test_chat_emits_tool_events_and_saves_complete_tool_trace(chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [
        {"content": '{"intent":"物流"}'}, {"tool_calls": [tool_call()]},
        {"chunks": ["订单正在运输中，", "位于上海转运中心。"]},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "物流单号SF635299210266到哪了"})
    events = read_events(response.text)
    assert [e["event"] for e in events] == ["conversation", "tool", "delta", "delta", "done"]
    assert events[1] == {"event": "tool", "name": "query_logistics", "label": "查询物流"}
    rows = fake_repository.messages[9001]
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1].tool_calls[0]["id"] == rows[2].tool_call_id == "call-1"
    assert "上海转运中心" in rows[2].content
    assert rows[-1].content == "订单正在运输中，位于上海转运中心。"


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["classification", "empty", "reply", "length"])
async def test_chat_failure_saves_user_but_not_incomplete_answer(failure, chat_client, graph_responses, fake_repository):
    reply_responses(graph_responses)
    if failure == "classification":
        graph_responses["items"] = [{"content": "not JSON"}]
    elif failure == "empty":
        graph_responses["items"][1] = {"content": ""}
    elif failure == "reply":
        graph_responses["items"][1] = {"chunks": ["部分回答"], "control": {"error": RuntimeError("stream failed")}}
    else:
        graph_responses["items"][1] = {"chunks": ["部分回答"], "finish_reason": "length"}
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查订单"})
    assert 'event: error' in response.text
    assert not any(e["event"] == "done" for e in read_events(response.text))
    assert [r.role for r in fake_repository.messages[9001]] == ["user"]


@pytest.mark.anyio
async def test_chat_saves_numbered_snapshot_and_streams_matching_sources(monkeypatch, chat_client, graph_responses, fake_repository):
    hits = [{"id": 12, "source_file": "配送.md", "section_path": "运费", "questions": "运费怎么算？", "answer": "满99元包邮。"}]
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=retrieval.RetrievalResult(hits, "matched", .9, .3, hits)))
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'}, {"tool_calls": [tool_call("query_faq", {"keyword": "运费"})]},
        {"content": "满99元包邮。[1]"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "订单运费"})
    events = read_events(response.text)
    citations = next(e["items"] for e in events if e["event"] == "citations")
    rows = fake_repository.messages[9001]
    assert json.loads(rows[-2].content)["hits"] == citations
    hits[0]["answer"] = "已修改"
    assert json.loads(rows[-2].content)["hits"][0]["answer"] == "满99元包邮。"
    assert rows[-1].content == "满99元包邮。[1]"


@pytest.mark.anyio
@pytest.mark.parametrize("status,write_fails", [("no_hit", False), ("low_score", False), ("matched", False), ("error", False), ("low_score", True)])
async def test_chat_records_only_low_confidence_faq_once_per_tool(monkeypatch, chat_client, graph_responses, fake_repository, caplog, status, write_fails):
    original = "那这个退货的事怎么说？"
    hit = {"id": 87, "source_file": "售后.md", "section_path": "退货", "questions": "退货条件", "answer": "证据原文", "score": .21}
    result = retrieval.RetrievalResult([hit] if status == "matched" else [], status, None if status == "no_hit" else .21, .3, [] if status == "no_hit" else [hit])
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=result, side_effect=ConnectionError("private endpoint") if status == "error" else None))
    writer = AsyncMock(side_effect=RuntimeError("private SQL") if write_fails else None)
    monkeypatch.setattr(low_confidence_repository, "add_question", writer)
    graph_responses["items"] = [
        {"content": '{"intent":"售后"}'}, {"tool_calls": [tool_call("query_faq", {"keyword": word}, f"faq-{i}") for i, word in enumerate(["条件", "运费"])]},
        {"content": "最终回复"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": original})
    assert read_events(response.text)[-1] == {"event": "done"}
    assert fake_repository.messages[9001][-1].content == "最终回复"
    assert "low_confidence" not in response.text
    if status in ("no_hit", "low_score"):
        assert writer.await_count == 2
        assert all(c.kwargs["raw_question"] == original for c in writer.await_args_list)
        if write_fails:
            assert "RuntimeError" in caplog.text and "private SQL" not in caplog.text
    else:
        writer.assert_not_awaited()


@pytest.mark.anyio
async def test_chat_final_save_failure_never_emits_done(monkeypatch, chat_client, graph_responses, fake_repository):
    reply_responses(graph_responses)
    async def save(*args, **kwargs):
        if args[1] == "assistant":
            raise RuntimeError("save failed")
        return await fake_repository.add_message(*args, **kwargs)
    monkeypatch.setattr(conversation_repository, "add_message", save)
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查订单"})
    assert "event: error" in response.text
    assert {"event": "done"} not in read_events(response.text)
    assert len(fake_repository.messages[9001]) == 1


@pytest.mark.anyio
async def test_closing_chat_cancels_model_and_does_not_save_partial_reply(graph_model, graph_responses, fake_repository):
    release, closed = asyncio.Event(), asyncio.Event()
    reply_responses(graph_responses, chunks=["首段", "后续"], control={"pause": release, "closed": closed})
    async with aclosing(stream_chat("u", None, "查订单", graph_model)) as events:
        assert (await anext(events))["event"] == "conversation"
        assert (await asyncio.wait_for(anext(events), 2))["event"] == "delta"
    await asyncio.wait_for(closed.wait(), 2)
    assert not release.is_set()
    assert [r.role for r in fake_repository.messages[9001]] == ["user"]


@pytest.mark.anyio
async def test_closing_api_body_closes_service_and_model(graph_model, graph_responses, fake_repository):
    from app.api.chat import chat

    release, closed = asyncio.Event(), asyncio.Event()
    reply_responses(graph_responses, chunks=["首段", "后续"], control={"pause": release, "closed": closed})
    response = await chat(ChatRequest(user_id="u", message="查订单"), model=graph_model)
    async with aclosing(response.body_iterator) as frames:
        assert '"event": "conversation"' in await anext(frames)
        assert '"text": "首段"' in await asyncio.wait_for(anext(frames), 2)
    await asyncio.wait_for(closed.wait(), 2)
    assert [r.role for r in fake_repository.messages[9001]] == ["user"]


@pytest.mark.anyio
async def test_chat_weak_pre_retrieval_stops_before_agent_and_records_once(monkeypatch, chat_client, graph_responses, fake_repository):
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=retrieval.RetrievalResult([], "no_hit", None, .3, [])))
    writer = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", writer)
    graph_responses["items"] = [{"content": '{"intent":"商品咨询"}'}]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "商品政策"})
    assert read_events(response.text)[-1] == {"event": "done"}
    assert len(graph_responses["requests"]) == 1
    writer.assert_awaited_once()
    assert writer.await_args.kwargs["raw_question"] == "商品政策"
    assert [r.role for r in fake_repository.messages[9001]] == ["user", "assistant"]


@pytest.mark.anyio
@pytest.mark.parametrize("stop", [False, True])
async def test_chat_saves_all_visible_text_across_tool_rounds(monkeypatch, chat_client, graph_responses, fake_repository, stop):
    from app.graph.nodes import agent_llm

    if stop:
        monkeypatch.setattr(agent_llm, "MAX_AGENT_STEPS", 1)
    graph_responses["items"] = [
        {"content": '{"intent":"物流"}'},
        {"content": "我来查询一下。", "tool_calls": [tool_call()], "same_chunk": True},
        {"content": "订单已发货。"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查物流1001"})
    events = read_events(response.text)
    text = "".join(e["text"] for e in events if e["event"] == "delta")
    rows = fake_repository.messages[9001]
    assert events[-1] == {"event": "done"}
    assert text.startswith("我来查询一下。") and len(text) > len("我来查询一下。")
    assert rows[-1].content == text
    assert rows[1].content == "我来查询一下。" and rows[1].tool_calls
    assert rows[2].tool_call_id == "call-1"
    assert len(graph_responses["requests"]) == (2 if stop else 3)
    if stop:
        assert not any(e["event"] == "tool" for e in events)
        assert json.loads(rows[2].content)["error"]["code"] == "agent_stopped"


@pytest.mark.anyio
async def test_failure_after_tool_prelude_keeps_audit_but_no_success_answer(chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [
        {"content": '{"intent":"物流"}'},
        {"content": "我来查询一下。", "tool_calls": [tool_call()]},
        {"content": "半段回答", "finish_reason": "length"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查物流1001"})
    assert "event: error" in response.text
    assert not any(e["event"] == "done" for e in read_events(response.text))
    rows = fake_repository.messages[9001]
    assert [r.role for r in rows] == ["user", "assistant", "tool"]
    assert rows[1].tool_calls


@pytest.mark.anyio
@pytest.mark.parametrize("question,intent", [
    ("我要投诉", "投诉"), ("转人工", "人工"),
    ("人工客服", "人工"), ("帮我建个工单", "人工"),
])
async def test_chat_offers_actions_only_after_reply_is_saved(question, intent, chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [{"content": json.dumps({"intent": intent}, ensure_ascii=False)}]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": question})
    events = read_events(response.text)
    assert [e["event"] for e in events] == ["conversation", "delta", "actions", "done"]
    assert events[1]["text"] == "您好，您可以选择转人工客服，或创建工单反馈问题。"
    assert events[2]["items"] == [{"type": "transfer_human"}, {"type": "create_ticket"}]
    assert [(r.role, r.content) for r in fake_repository.messages[9001]] == [
        ("user", question), ("assistant", events[1]["text"]),
    ]
    assert len(graph_responses["requests"]) == 1


@pytest.mark.anyio
async def test_complaint_save_failure_sends_neither_actions_nor_done(monkeypatch, chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [{"content": '{"intent":"人工"}'}]
    async def save(*args, **kwargs):
        if args[1] == "assistant":
            raise RuntimeError("save failed")
        return await fake_repository.add_message(*args, **kwargs)
    monkeypatch.setattr(conversation_repository, "add_message", save)
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "转人工"})
    assert "event: error" in response.text
    assert [e["event"] for e in read_events(response.text)] == ["conversation", "delta"]
    assert [r.role for r in fake_repository.messages[9001]] == ["user"]


@pytest.mark.anyio
async def test_checkpoints_continue_turn_without_reloading_or_duplicating_history(monkeypatch, graph_model, graph_responses, fake_repository):
    loads = AsyncMock(wraps=fake_repository.list_messages)
    monkeypatch.setattr(conversation_repository, "list_messages", loads)
    reply_responses(graph_responses, "请提供订单号。")
    assert [e async for e in stream_chat("u", 1001, "帮我查订单", graph_model)][-1]["event"] == "done"
    reply_responses(graph_responses, "订单已发货。")
    assert [e async for e in stream_chat("u", 1001, "1001", graph_model)][-1]["event"] == "done"

    assert loads.await_count == 1
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer)
    state = await graph.aget_state({"configurable": {"thread_id": "conversation:1001"}})
    assert [m.content for m in state.values["messages"]] == ["帮我查订单", "请提供订单号。", "1001", "订单已发货。"]
    assert not state.next
    assert state.values["agent_steps"] == 1
    assert state.values["tokens_used"] == 15
    assert [t["node"] for t in state.values["trace"]] == ["coref", "classify_intent", "agent_llm"]


@pytest.mark.anyio
async def test_checkpoint_isolates_conversations_and_reloads_after_memory_reset(monkeypatch, graph_model, graph_responses, fake_repository):
    reply_responses(graph_responses, "第一会话回答")
    _ = [e async for e in stream_chat("u", 1001, "第一问", graph_model)]
    reply_responses(graph_responses, "第二会话回答")
    _ = [e async for e in stream_chat("u", 1002, "第二问", graph_model)]
    assert [m["content"] for m in graph_responses["requests"][-1]["messages"][1:]] == ["第二问"]

    monkeypatch.setattr(chat_service, "checkpointer", InMemorySaver())
    reply_responses(graph_responses, "回载后的回答")
    _ = [e async for e in stream_chat("u", 1001, "继续第一问", graph_model)]
    assert [m["content"] for m in graph_responses["requests"][-1]["messages"][1:]] == ["第一问", "第一会话回答", "继续第一问"]
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer)
    snapshot = await graph.aget_state({"configurable": {"thread_id": "conversation:1001"}})
    assert len(snapshot.values["messages"]) == 4
    assert "第二问" not in str(snapshot.values)


@pytest.mark.anyio
async def test_checkpoint_resets_retrieval_and_actions_for_next_business_turn(monkeypatch, graph_model, graph_responses):
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "规则.md"}
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit])))
    graph_responses["items"] = [{"content": '{"intent":"商品咨询"}'}, {"content": "满99元包邮。[1]"}]
    _ = [e async for e in stream_chat("u", 1001, "运费？", graph_model)]
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer)
    config = {"configurable": {"thread_id": "conversation:1001"}}
    first = await graph.aget_state(config)
    assert isinstance(first.values["retrieval_result"], retrieval.RetrievalResult)
    assert first.values["citations"][0]["n"] == 1

    graph_responses["items"] = [{"content": '{"intent":"人工"}'}]
    _ = [e async for e in stream_chat("u", 1001, "转人工", graph_model)]
    second = await graph.aget_state(config)
    assert second.values["retrieval_result"] is None
    assert second.values["citations"] == []
    assert second.values["agent_steps"] == second.values["tokens_used"] == 0
    assert len(second.values["suggested_actions"]) == 2

    reply_responses(graph_responses, "请提供订单号。")
    events = [e async for e in stream_chat("u", 1001, "查订单", graph_model)]
    third = await graph.aget_state(config)
    assert third.values["suggested_actions"] == []
    assert third.values["evidence_sufficient"] is None
    assert third.values["agent_stop_reason"] is None
    assert not any(e["event"] in ("actions", "citations") for e in events)


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [False, True])
async def test_unsuccessful_turn_does_not_leave_checkpoint(monkeypatch, graph_model, graph_responses, cancel):
    if cancel:
        closed, release = asyncio.Event(), asyncio.Event()
        reply_responses(graph_responses, chunks=["半段", "后续"], control={"pause": release, "closed": closed})
        async with aclosing(stream_chat("u", 1001, "查订单", graph_model)) as events:
            await anext(events)
            await asyncio.wait_for(anext(events), 2)
        await asyncio.wait_for(closed.wait(), 2)
    else:
        async def save(*args, **kwargs):
            if args[1] == "assistant":
                raise RuntimeError("save failed")
        monkeypatch.setattr(conversation_repository, "add_message", save)
        reply_responses(graph_responses)
        with pytest.raises(RuntimeError):
            _ = [e async for e in stream_chat("u", 1001, "查订单", graph_model)]
    assert await chat_service.checkpointer.aget_tuple({"configurable": {"thread_id": "conversation:1001"}}) is None
