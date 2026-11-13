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
from langchain_core.messages import HumanMessage
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeRepository:
    def __init__(self) -> None:
        self.messages: dict[int, list[SimpleNamespace]] = {}
        self.next_message_id = 1

    async def resolve_conversation(self, user_id: str, conversation_id: int | None):
        return SimpleNamespace(id=conversation_id or 9001, user_id=user_id, summary=None,
                               summary_upto_msg_id=None, layer1_from_msg_id=None)

    async def list_messages(self, conversation_id: int) -> list[SimpleNamespace]:
        return list(self.messages.get(conversation_id, []))

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str | None,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
        *,
        reply_context: dict | None = None,
    ) -> SimpleNamespace:
        message = SimpleNamespace(
            id=self.next_message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
            reply_context=reply_context,
        )
        self.next_message_id += 1
        self.messages.setdefault(conversation_id, []).append(message)
        return message


@pytest.fixture(autouse=True)
def fake_repository(monkeypatch) -> FakeRepository:
    monkeypatch.setattr(chat_service, "checkpointer", InMemorySaver(serde=chat_service.checkpointer.serde), raising=False)
    fake = FakeRepository()
    monkeypatch.setattr(conversation_repository, "resolve_conversation", fake.resolve_conversation)
    monkeypatch.setattr(conversation_repository, "get_conversation", AsyncMock(return_value=None))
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
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": text, **reply},
    ]


@pytest.fixture
def trace_exporter(monkeypatch):
    from uuid import uuid4

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from app.core import tracing

    exporter = InMemorySpanExporter()
    langfuse = tracing.Langfuse
    monkeypatch.setattr(tracing.settings, "langfuse_base_url", "http://127.0.0.1:1")
    monkeypatch.setattr(tracing.settings, "langfuse_public_key", f"pk-lf-{uuid4()}")
    monkeypatch.setattr(tracing.settings, "langfuse_secret_key", "sk-lf-test")
    monkeypatch.setattr(tracing, "Langfuse", lambda **kwargs: langfuse(
        **kwargs, tracer_provider=TracerProvider(), span_exporter=exporter,
    ))
    tracing.start_tracing()
    try:
        yield exporter
    finally:
        tracing.stop_tracing()


@pytest.mark.anyio
async def test_chat_exports_nested_traces_across_resume(
    monkeypatch, chat_client, graph_responses, order_repositories, trace_exporter,
):
    from app.core import tracing

    hit = {"id": 7, "questions": "售后规则", "answer": "需核实原因", "score": .9}
    monkeypatch.setattr(retrieval, "search_knowledge_multi_query", AsyncMock(
        return_value=retrieval.RetrievalResult([], "low_score", .1, .28, [hit]),
    ))
    pending = await pause_order(chat_client, graph_responses)
    graph_responses["items"] = [{"content": "请补充原因。"}]
    response = await chat_client.post("/api/chat/resume", json={
        "user_id": "u", "conversation_id": 9001, "interrupt_id": pending["interrupt_id"],
        "order_id": pending["orders"][0]["order_id"],
    })
    assert read_events(response.text)[-1]["event"] == "done"
    tracing.client.flush()
    spans = trace_exporter.get_finished_spans()
    roots = {span.name: span for span in spans if span.parent is None}
    assert set(roots) == {"chat.start", "chat.resume"}
    start, resume = roots["chat.start"], roots["chat.resume"]
    assert start.context.trace_id != resume.context.trace_id
    for root, status in [(start, "paused"), (resume, "success")]:
        attrs = root.attributes
        assert attrs["session.id"] == "conversation:9001"
        assert attrs["langfuse.observation.metadata.turn_id"] == 1
        assert attrs["langfuse.observation.metadata.status"] == status
        intent = next(s for s in spans if s.name == "intent-tagged"
                      and s.context.trace_id == root.context.trace_id)
        assert intent.attributes["langfuse.trace.metadata.intent"] == "退款退货"
        generation = next(s for s in spans if s.context.trace_id == root.context.trace_id
                          and s.attributes.get("langfuse.observation.type") == "generation")
        assert generation.parent is not None
        assert "langfuse.observation.usage_details" in generation.attributes
    retrieval_span = next(s for s in spans if s.name == "retrieve_knowledge")
    assert "需核实原因" in json.dumps(
        json.loads(retrieval_span.attributes["langfuse.observation.output"]), ensure_ascii=False,
    )


@pytest.mark.anyio
async def test_chat_masks_sensitive_data_in_export(chat_client, graph_responses, trace_exporter):
    from app.core import tracing

    reply_responses(graph_responses, '{"提示":"联系 13812345678 或 secret@example.com",'
                    '"收货地址":"测试地址123","Cookie":"sid=test-private"}')
    response = await chat_client.post("/api/chat", json={
        "user_id": "u", "message": '查订单，手机号 13812345678，{"api_key":"secret-example-key"}'
        '\nAuthorization: Basic dXNlcjpwYXNz\nCookie: session=first-secret; auth_token=second-secret',
    })
    assert read_events(response.text)[-1]["event"] == "done"
    tracing.client.flush()
    values = []
    for span in trace_exporter.get_finished_spans():
        for key, value in span.attributes.items():
            if key in {"langfuse.observation.input", "langfuse.observation.output"}:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            values.append(str(value))
    attributes = "\n".join(values)
    assert "联系" in attributes
    for secret in ["13812345678", "secret@example.com", "secret-example-key", "测试地址123",
                   "sid=test-private", "dXNlcjpwYXNz", "first-secret", "second-secret"]:
        assert secret not in attributes


@pytest.mark.anyio
async def test_trace_counts_cumulative_stream_usage_once(chat_client, graph_responses, trace_exporter):
    from app.core import tracing

    reply_responses(graph_responses, chunks=["正在", "配送"], repeat_usage=True)
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查订单"})
    assert read_events(response.text)[-1]["event"] == "done"
    tracing.client.flush()
    usage = [json.loads(s.attributes["langfuse.observation.usage_details"])
             for s in trace_exporter.get_finished_spans()
             if s.attributes.get("langfuse.observation.type") == "generation"]
    assert [value["total"] for value in usage] == [15, 15]


@pytest.mark.anyio
async def test_trace_drops_raw_graph_error_details(monkeypatch, chat_client, graph_responses, trace_exporter):
    from app.core import tracing

    async def fail(*args, **kwargs):
        raise RuntimeError("配送信息包含 private-error@example.com")

    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", fail)
    graph_responses["items"] = [{"content": '{"intent":"商品咨询","confidence":0.95}'}]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "猫窝怎么洗？"})
    assert "event: error" in response.text
    tracing.client.flush()
    spans = trace_exporter.get_finished_spans()
    assert any(s.attributes.get("langfuse.observation.level") == "ERROR" for s in spans)
    assert "private-error@example.com" not in str([
        (dict(s.attributes), s.status.description, [dict(event.attributes) for event in s.events])
        for s in spans
    ])


@pytest.mark.anyio
async def test_chat_exports_tool_call(chat_client, graph_responses, trace_exporter):
    from app.core import tracing

    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"tool_calls": [tool_call("query_order", {"order_id": "1001"})]},
        {"content": "订单正在配送。"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查订单1001"})
    assert read_events(response.text)[-1]["event"] == "done"
    tracing.client.flush()
    spans = trace_exporter.get_finished_spans()
    tool = next(s for s in spans if s.name == "query_order" and
                s.attributes.get("langfuse.observation.type") == "tool")
    assert "1001" in tool.attributes["langfuse.observation.input"]
    assert "1001" in tool.attributes["langfuse.observation.output"]
    node = next(s for s in spans if s.name == "agent_tools")
    assert tool.parent.span_id == node.context.span_id


def tool_call(name="query_logistics", args=None, call_id="call-1"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(args if args is not None else {"tracking_no": "SF635299210266"}),
    }}


def test_chat_request_uses_user_and_optional_conversation_id():
    assert ChatRequest(user_id="user-1", message="你好").conversation_id is None
    assert ChatRequest(user_id="user-1", conversation_id=1001, message="继续").conversation_id == 1001


@pytest.mark.anyio
async def test_chat_streams_reply_and_saves_history(chat_client, graph_responses, fake_repository, graph_model, tool_specs):
    reply_responses(graph_responses, "请提供订单号。", chunks=["请提供", "订单号。"])
    response = await chat_client.post("/api/chat", json={"user_id": "u", "conversation_id": 1001, "message": "查订单"})
    assert response.status_code == 200
    assert read_events(response.text) == [
        {"event": "conversation", "conversation_id": 1001},
        {"event": "delta", "text": "请提供"}, {"event": "delta", "text": "订单号。"},
        {"event": "done", "message_id": 2},
    ]
    rows = fake_repository.messages[1001]
    assert [(r.role, r.content) for r in rows] == [("user", "查订单"), ("assistant", "请提供订单号。")]
    final_messages = graph_responses["requests"][-1]["messages"]
    assert [m["content"] for m in final_messages if m["role"] == "user"] == ["查订单"]
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    snapshot = await graph.aget_state(chat_service._config(1001))
    users = [m for m in snapshot.values["messages"] if isinstance(m, HumanMessage)]
    assert [(m.id, m.content) for m in users] == [("db-1", "查订单")]


@pytest.mark.anyio
@pytest.mark.parametrize("reset_checkpoint", [False, True])
async def test_user_message_ids_survive_continuation_and_reload(
    chat_client, graph_responses, fake_repository, graph_model, reset_checkpoint, tool_specs,
):
    reply_responses(graph_responses, "请提供订单号。")
    await chat_client.post("/api/chat", json={"user_id": "u", "message": "查订单"})
    if reset_checkpoint:
        await chat_service.checkpointer.adelete_thread("conversation:9001")
    graph_responses["items"] = [
        {"content": "查询订单1001"},
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "订单已签收。"},
    ]
    response = await chat_client.post("/api/chat", json={
        "user_id": "u", "conversation_id": 9001, "message": "订单1001",
    })
    assert read_events(response.text)[-1]["event"] == "done"
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    snapshot = await graph.aget_state(chat_service._config(9001))
    users = [m for m in snapshot.values["messages"] if isinstance(m, HumanMessage)]
    assert [(m.id, m.content) for m in users] == [
        ("db-1", "查订单"), ("db-3", "订单1001"),
    ]
    assert len(fake_repository.messages[9001]) == 4
    if reset_checkpoint:
        assert snapshot.values["messages"][1].id == "db-2"


@pytest.mark.anyio
async def test_reload_keeps_long_history_in_state_and_trims_only_model_input(
    chat_client, graph_responses, fake_repository, graph_model, tool_specs,
):
    old_question = "早期订单线索：" + "old order detail " * 1000
    old_answer = "早期答复内容：" + "old reply detail " * 1000
    for role, content in [
        ("user", old_question), ("assistant", old_answer),
        ("user", "最近查询订单1001"), ("assistant", "最近订单已经签收"),
    ]:
        await fake_repository.add_message(9001, role, content)
    graph_responses["items"] = [
        {"content": "查询订单1001的状态"},
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "订单1001已签收。"},
    ]

    response = await chat_client.post("/api/chat", json={
        "user_id": "u", "conversation_id": 9001, "message": "它现在怎么样了？",
    })

    assert read_events(response.text)[-1]["event"] == "done"
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    snapshot = await graph.aget_state(chat_service._config(9001))
    assert [(m.id, m.content) for m in snapshot.values["messages"][:5]] == [
        ("db-1", old_question), ("db-2", old_answer),
        ("db-3", "最近查询订单1001"), ("db-4", "最近订单已经签收"),
        ("db-5", "它现在怎么样了？"),
    ]
    assert len(snapshot.values["messages"]) == len(fake_repository.messages[9001]) == 6
    # 三次模型请求都使用裁短副本，保留近期线索，不携带超预算的早期原文。
    assert len(graph_responses["requests"]) == 3
    for request in graph_responses["requests"]:
        content = json.dumps(request["messages"], ensure_ascii=False)
        assert "早期订单线索" not in content
        assert "早期答复内容" not in content
        assert "最近查询订单1001" in content
        assert "最近订单已经签收" in content


@pytest.mark.anyio
@pytest.mark.parametrize("middle_over_budget", [False, True])
async def test_long_history_downgrades_before_background_summary(
    monkeypatch, chat_client, graph_responses, fake_repository, middle_over_budget,
):
    conversation = SimpleNamespace(
        id=9001, user_id="u", summary=None, summary_upto_msg_id=None, layer1_from_msg_id=None,
    )
    monkeypatch.setattr(conversation_repository, "resolve_conversation", AsyncMock(return_value=conversation))
    monkeypatch.setattr(conversation_repository, "get_conversation", AsyncMock(return_value=conversation))
    # 短问题这一组略超最近层 2800 token，长问题这一组截短后也超中间层 1200 token。
    old_question = "之前的订单1001。" + ("old order " * 150 if middle_over_budget else "")
    old_answer = "订单1001已签收。" + "extra reply details " * 170
    for role, content in [("user", old_question), ("assistant", old_answer),
                          ("user", "最近问订单1002"), ("assistant", "最近的答复")]:
        await fake_repository.add_message(9001, role, content)
    downgraded, saving, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def advance(conversation_id, msg_id):
        assert (conversation_id, msg_id) == (9001, 2)
        conversation.layer1_from_msg_id = msg_id
        downgraded.set()

    async def append(conversation_id, from_msg_id, upto_msg_id, content):
        assert (conversation_id, from_msg_id, upto_msg_id) == (9001, 1, 2)
        saving.set()
        await release.wait()
        conversation.summary = content
        conversation.summary_upto_msg_id = upto_msg_id
        return 1

    monkeypatch.setattr(conversation_repository, "update_layer1_from", advance)
    monkeypatch.setattr(conversation_repository, "append_summary_segment", append)
    graph_responses["items"] = [
        {"content": "查询订单1002"}, {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "当前答复"}, {"content": "用户之前问了订单1001，已签收。"},
    ]
    first = await chat_client.post("/api/chat", json={
        "user_id": "u", "conversation_id": 9001, "message": "查这一单",
    })
    assert read_events(first.text)[-1]["event"] == "done"
    await asyncio.wait_for(downgraded.wait(), 2)
    if middle_over_budget:
        await asyncio.wait_for(saving.wait(), 2)
        assert conversation.summary_upto_msg_id is None
        summary_request = graph_responses["requests"][-1]
        assert old_answer in json.dumps(summary_request["messages"], ensure_ascii=False)
    release.set()
    if task := chat_service._context_tasks.get(9001):
        await asyncio.wait_for(task, 2)
    assert conversation.summary_upto_msg_id == (2 if middle_over_budget else None)
    assert len(graph_responses["requests"]) == (4 if middle_over_budget else 3)

    graph_responses["items"] = [
        {"content": "查询早期订单1001"}, {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "之前的订单1001已签收。"},
    ]
    second = await chat_client.post("/api/chat", json={
        "user_id": "u", "conversation_id": 9001, "message": "最早那单怎么样？",
    })
    assert read_events(second.text)[-1]["event"] == "done"
    requests = graph_responses["requests"][-3:]
    agent_input = json.dumps(requests[-1]["messages"], ensure_ascii=False)
    assert "订单1001" in agent_input and old_answer not in agent_input
    if middle_over_budget:
        for request in requests:
            assert conversation.summary in json.dumps(request["messages"], ensure_ascii=False)
    assert (await fake_repository.list_messages(9001))[1].content == old_answer


@pytest.mark.anyio
async def test_chat_sends_previous_history_and_ignores_tool_trace(chat_client, graph_responses, fake_repository):
    fake_repository.messages[1002] = [
        SimpleNamespace(id=1, role="user", content="查询订单", tool_calls=None),
        SimpleNamespace(id=2, role="assistant", content=None, tool_calls=[{"id": "old-call"}]),
        SimpleNamespace(id=3, role="tool", content="工具原始结果", tool_calls=None),
        SimpleNamespace(id=4, role="assistant", content="订单已经发货", tool_calls=None),
    ]
    fake_repository.next_message_id = 5
    reply_responses(graph_responses, "第一轮回答")
    graph_responses["items"].insert(0, {"content": "第一问"})
    await chat_client.post("/api/chat", json={"user_id": "u", "conversation_id": 1002, "message": "第一问"})
    reply_responses(graph_responses, "第二轮回答")
    graph_responses["items"].insert(0, {"content": "第二问"})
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
        {"content": '{"intent":"物流","confidence":0.95}'}, {"tool_calls": [tool_call()]},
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
async def test_order_then_mcp_logistics_discovers_tools_once(chat_client, graph_responses, fake_repository, monkeypatch, logistics_spec):
    from app.tools import registry, mcp_client

    discoveries = []

    async def discover():
        discoveries.append("logistics")
        return {"logistics": [logistics_spec.tool]}

    monkeypatch.setattr(registry, "_registry", {name: spec for name, spec in registry._registry.items() if name != "query_logistics"})
    monkeypatch.setattr(mcp_client, "fetch_mcp_tools", discover)
    graph_responses["items"] = [
        {"content": '{"intent":"物流","confidence":0.95}'},
        {"tool_calls": [tool_call("query_order", {"order_id": "1001"}, "order-1")]},
        {"tool_calls": [tool_call("query_logistics", {"tracking_no": "SF635299210266"}, "logistics-1")]},
        {"content": "模拟订单正在运输中，位于上海转运中心。"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "订单1001到哪了"})
    events = read_events(response.text)

    assert [event["name"] for event in events if event["event"] == "tool"] == ["query_order", "query_logistics"]
    results = [row for row in fake_repository.messages[9001] if row.role == "tool"]
    assert json.loads(results[0].content)["tracking_no"] == json.loads(results[1].content)["tracking_no"] == "SF635299210266"
    assert discoveries == ["logistics"]
    assert events[-1]["event"] == "done"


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
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=retrieval.RetrievalResult(hits, "matched", .9, .3, hits)))
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'}, {"tool_calls": [tool_call("query_faq", {"keyword": "运费"})]},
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
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=result, side_effect=ConnectionError("private endpoint") if status == "error" else None))
    writer = AsyncMock(side_effect=RuntimeError("private SQL") if write_fails else None)
    monkeypatch.setattr(low_confidence_repository, "add_question", writer)
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'}, {"tool_calls": [tool_call("query_faq", {"keyword": word}, f"faq-{i}") for i, word in enumerate(["条件", "运费"])]},
        {"content": "最终回复"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": original})
    assert read_events(response.text)[-1] == {"event": "done", "message_id": fake_repository.messages[9001][-1].id}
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
async def test_chat_final_save_failure_never_emits_done(
    monkeypatch, chat_client, graph_responses, fake_repository, trace_exporter,
):
    from app.core import tracing

    reply_responses(graph_responses)
    async def save(*args, **kwargs):
        if args[1] == "assistant":
            raise RuntimeError("save failed")
        return await fake_repository.add_message(*args, **kwargs)
    monkeypatch.setattr(conversation_repository, "add_message", save)
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查订单"})
    assert "event: error" in response.text
    assert not any(event["event"] == "done" for event in read_events(response.text))
    assert len(fake_repository.messages[9001]) == 1
    tracing.client.flush()
    root = next(s for s in trace_exporter.get_finished_spans() if s.name == "chat.start")
    assert root.attributes["langfuse.observation.metadata.status"] == "error"
    assert root.attributes["langfuse.observation.metadata.error_type"] == "RuntimeError"


@pytest.mark.anyio
async def test_closing_chat_cancels_model_and_does_not_save_partial_reply(
    graph_model, graph_responses, fake_repository, trace_exporter,
):
    from app.core import tracing

    release, closed = asyncio.Event(), asyncio.Event()
    reply_responses(graph_responses, chunks=["首段", "后续"], control={"pause": release, "closed": closed})
    async with aclosing(stream_chat("u", None, "查订单", graph_model)) as events:
        assert (await anext(events))["event"] == "conversation"
        assert (await asyncio.wait_for(anext(events), 2))["event"] == "delta"
    await asyncio.wait_for(closed.wait(), 2)
    assert not release.is_set()
    assert [r.role for r in fake_repository.messages[9001]] == ["user"]
    tracing.client.flush()
    root = next(s for s in trace_exporter.get_finished_spans() if s.name == "chat.start")
    assert root.attributes["langfuse.observation.metadata.status"] == "cancelled"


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
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=retrieval.RetrievalResult([], "no_hit", None, .3, [])))
    writer = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", writer)
    graph_responses["items"] = [{"content": '{"intent":"商品咨询","confidence":0.95}'}]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "商品政策"})
    assert read_events(response.text)[-1] == {"event": "done", "message_id": fake_repository.messages[9001][-1].id}
    assert len(graph_responses["requests"]) == 1
    writer.assert_awaited_once()
    assert writer.await_args.kwargs["raw_question"] == "商品政策"
    assert [r.role for r in fake_repository.messages[9001]] == ["user", "assistant"]


@pytest.mark.anyio
@pytest.mark.parametrize("stop", [False, True])
async def test_chat_saves_all_visible_text_across_tool_rounds(monkeypatch, chat_client, graph_responses, fake_repository, stop):
    from app.graph.nodes import agent_llm

    if stop:
        monkeypatch.setattr(agent_llm.settings, "max_agent_steps", 1)
    graph_responses["items"] = [
        {"content": '{"intent":"物流","confidence":0.95}'},
        {"content": "我来查询一下。", "tool_calls": [tool_call()], "same_chunk": True},
        {"content": "订单已发货。"},
    ]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "查物流1001"})
    events = read_events(response.text)
    text = "".join(e["text"] for e in events if e["event"] == "delta")
    rows = fake_repository.messages[9001]
    assert events[-1] == {"event": "done", "message_id": rows[-1].id}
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
        {"content": '{"intent":"物流","confidence":0.95}'},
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
    graph_responses["items"] = [{"content": json.dumps({"intent": intent, "confidence": .95}, ensure_ascii=False)}]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": question})
    events = read_events(response.text)
    assert [e["event"] for e in events] == ["conversation", "delta", "actions", "done"]
    assert events[1]["text"] == "您好，您可以选择转人工客服，或创建工单反馈问题。"
    assert events[2]["items"] == [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {
        "ticket_type": "投诉" if intent == "投诉" else "咨询", "description": question,
    }}]
    assert [(r.role, r.content) for r in fake_repository.messages[9001]] == [
        ("user", question), ("assistant", events[1]["text"]),
    ]
    assert len(graph_responses["requests"]) == 1


@pytest.mark.anyio
async def test_other_intent_returns_guidance_without_agent_or_actions(chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [{"content": '{"intent":"其他","confidence":0.8}'}]
    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "帮我写代码"})
    events = read_events(response.text)
    assert [e["event"] for e in events] == ["conversation", "delta", "done"]
    assert "具体描述" in events[1]["text"]
    assert len(graph_responses["requests"]) == 1
    assert fake_repository.messages[9001][-1].content == events[1]["text"]


@pytest.mark.anyio
async def test_complaint_save_failure_sends_neither_actions_nor_done(monkeypatch, chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [{"content": '{"intent":"人工","confidence":0.95}'}]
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
async def test_checkpoints_continue_turn_without_reloading_or_duplicating_history(monkeypatch, graph_model, graph_responses, fake_repository, tool_specs):
    loads = AsyncMock(wraps=fake_repository.list_messages)
    monkeypatch.setattr(conversation_repository, "list_messages", loads)
    reply_responses(graph_responses, "请提供订单号。")
    assert [e async for e in stream_chat("u", 1001, "帮我查订单", graph_model)][-1]["event"] == "done"
    reply_responses(graph_responses, "订单已发货。")
    graph_responses["items"].insert(0, {"content": "查询订单1001"})
    assert [e async for e in stream_chat("u", 1001, "1001", graph_model)][-1]["event"] == "done"

    assert loads.await_count == 1
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    state = await graph.aget_state({"configurable": {"thread_id": "conversation:1001"}})
    assert [m.content for m in state.values["messages"]] == ["帮我查订单", "请提供订单号。", "1001", "订单已发货。"]
    assert not state.next
    assert state.values["agent_steps"] == 1
    assert state.values["tokens_used"] == 15
    assert [t["node"] for t in state.values["trace"]] == ["coref", "classify_intent", "agent_llm"]


@pytest.mark.anyio
async def test_checkpoint_isolates_conversations_and_reloads_after_memory_reset(monkeypatch, graph_model, graph_responses, fake_repository, tool_specs):
    reply_responses(graph_responses, "第一会话回答")
    _ = [e async for e in stream_chat("u", 1001, "第一问", graph_model)]
    reply_responses(graph_responses, "第二会话回答")
    _ = [e async for e in stream_chat("u", 1002, "第二问", graph_model)]
    assert [m["content"] for m in graph_responses["requests"][-1]["messages"][1:]] == ["第二问"]

    monkeypatch.setattr(chat_service, "checkpointer", InMemorySaver())
    reply_responses(graph_responses, "回载后的回答")
    graph_responses["items"].insert(0, {"content": "继续第一问"})
    _ = [e async for e in stream_chat("u", 1001, "继续第一问", graph_model)]
    assert [m["content"] for m in graph_responses["requests"][-1]["messages"][1:]] == ["第一问", "第一会话回答", "继续第一问"]
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    snapshot = await graph.aget_state({"configurable": {"thread_id": "conversation:1001"}})
    assert len(snapshot.values["messages"]) == 4
    assert "第二问" not in str(snapshot.values)


@pytest.mark.anyio
async def test_checkpoint_resets_retrieval_and_actions_for_next_business_turn(monkeypatch, graph_model, graph_responses, tool_specs):
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "规则.md"}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit])))
    graph_responses["items"] = [
        {"content": '{"intent":"商品咨询","confidence":0.95}'},
        {"content": '{"useful":true,"reason":"证据明确"}'},
        {"content": "满99元包邮。[1]"},
    ]
    _ = [e async for e in stream_chat("u", 1001, "运费？", graph_model)]
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    config = {"configurable": {"thread_id": "conversation:1001"}}
    first = await graph.aget_state(config)
    assert isinstance(first.values["retrieval_result"], retrieval.RetrievalResult)
    assert first.values["citations"][0]["n"] == 1

    graph_responses["items"] = [{"content": "转人工"}, {"content": '{"intent":"人工","confidence":0.95}'}]
    _ = [e async for e in stream_chat("u", 1001, "转人工", graph_model)]
    second = await graph.aget_state(config)
    assert second.values["retrieval_result"] is None
    assert second.values["citations"] == []
    assert second.values["agent_steps"] == second.values["tokens_used"] == 0
    assert len(second.values["suggested_actions"]) == 2

    reply_responses(graph_responses, "请提供订单号。")
    graph_responses["items"].insert(0, {"content": "查订单"})
    events = [e async for e in stream_chat("u", 1001, "查订单", graph_model)]
    third = await graph.aget_state(config)
    assert third.values["suggested_actions"] == []
    assert third.values["evidence_sufficient"] is None
    assert third.values["agent_stop_reason"] is None
    assert not any(e["event"] in ("actions", "citations") for e in events)


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [False, True])
async def test_unsuccessful_turn_does_not_leave_checkpoint(monkeypatch, graph_model, graph_responses, cancel, fake_repository):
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
            return await fake_repository.add_message(*args, **kwargs)
        monkeypatch.setattr(conversation_repository, "add_message", save)
        reply_responses(graph_responses)
        with pytest.raises(RuntimeError):
            _ = [e async for e in stream_chat("u", 1001, "查订单", graph_model)]
    assert await chat_service.checkpointer.aget_tuple({"configurable": {"thread_id": "conversation:1001"}}) is None


@pytest.mark.anyio
async def test_refund_pauses_for_order_without_running_retrieval(monkeypatch, chat_client, graph_responses, fake_repository):
    search = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_with_expansion', search)
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', search)
    graph_responses['items'] = [{'content': '{"intent":"退款退货","confidence":0.95}'}]

    response = await chat_client.post('/api/chat', json={'user_id':'u','message':'我要退货'})

    events = read_events(response.text)
    assert [e['event'] for e in events] == ['conversation', 'interrupt']
    assert events[-1]['type'] == 'select_order'
    assert len(events[-1]['orders']) == 3
    assert all(order['is_mock'] for order in events[-1]['orders'])
    search.assert_not_awaited()
    assert len(graph_responses['requests']) == 1
    assert [row.role for row in fake_repository.messages[9001]] == ['user']
    snapshot = await chat_service.checkpointer.aget_tuple({'configurable':{'thread_id':'conversation:9001'}})
    assert snapshot is not None


@pytest.fixture
def order_repositories(monkeypatch, fake_repository):
    monkeypatch.setattr(conversation_repository, 'get_conversation', AsyncMock(return_value=
        SimpleNamespace(id=9001, user_id='u', status='进行中')))
    monkeypatch.setattr(conversation_repository, 'touch_conversation', AsyncMock())


async def pause_order(chat_client, graph_responses, intent='退款退货'):
    graph_responses['items'] = [{'content': json.dumps({'intent':intent,'confidence':.95})}]
    response = await chat_client.post('/api/chat', json={'user_id':'u','message':'这单需要售后处理'})
    return read_events(response.text)[-1]


@pytest.mark.anyio
async def test_refund_reads_order_id_from_question_without_opening_picker(
    monkeypatch, chat_client, graph_responses, fake_repository,
):
    search = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', search)
    graph_responses['items'] = [{'content':'{"intent":"退款退货","confidence":0.95}'},
                               {'content':'订单1002运输中，请说明退款原因。'}]

    response = await chat_client.post('/api/chat', json={'user_id':'u', 'message':'订单1002我要退款'})

    events = read_events(response.text)
    assert [event['event'] for event in events] == ['conversation', 'delta', 'done']
    assert json.loads(search.call_args.kwargs['context'])['order_id'] == '1002'
    assert [message.role for message in fake_repository.messages[9001]] == ['user', 'assistant']


@pytest.mark.anyio
@pytest.mark.parametrize(("intent", "question"), [
    ("订单", "帮我查一下订单"), ("物流", "帮我查一下物流"),
])
async def test_business_query_selects_order_then_continues_original_lookup(
    monkeypatch, chat_client, graph_responses, order_repositories, fake_repository,
    logistics_spec, intent, question,
):
    search = AsyncMock()
    monkeypatch.setattr(retrieval, "search_knowledge_multi_query", search)
    graph_responses["items"] = [{"content": json.dumps({
        "intent": intent, "confidence": .95, "order_query": "select",
    })}]

    initial = await chat_client.post("/api/chat", json={"user_id": "u", "message": question})
    conversation, pending = read_events(initial.text)
    assert pending["type"] == "select_order"
    assert [order["order_id"] for order in pending["orders"]] == ["1001", "1002", "1003"]
    assert len(graph_responses["requests"]) == 1

    graph_responses["items"] = [
        {"tool_calls": [tool_call("query_order", {"order_id": "1002"}, "picked-order")]},
        *([{"tool_calls": [tool_call("query_logistics", {"tracking_no": "SF635299210267"}, "picked-logistics")]}]
          if intent == "物流" else []),
        {"content": "模拟查询结果，订单 1002 运输中。"},
    ]
    resumed = await chat_client.post("/api/chat/resume", json={
        "user_id": "u", "conversation_id": conversation["conversation_id"],
        "interrupt_id": pending["interrupt_id"], "order_id": "1002",
    })
    events = read_events(resumed.text)
    assert events[1]["event"] == "order_selected"
    assert events[1]["order"]["order_id"] == "1002"
    assert [event["name"] for event in events if event["event"] == "tool"] == (
        ["query_order", "query_logistics"] if intent == "物流" else ["query_order"]
    )
    assert events[-1]["event"] == "done"
    request = graph_responses["requests"][1]["messages"]
    assert question in str(request) and "1002" in str(request)
    search.assert_not_awaited()
    assert fake_repository.messages[9001][-1].content == "模拟查询结果，订单 1002 运输中。"


@pytest.mark.anyio
async def test_order_list_answers_without_pausing_or_calling_agent(chat_client, graph_responses, fake_repository):
    graph_responses["items"] = [{"content": json.dumps({
        "intent": "订单", "confidence": .95, "order_query": "list",
    })}]

    response = await chat_client.post("/api/chat", json={"user_id": "u", "message": "我有哪些订单？"})

    events = read_events(response.text)
    assert [event["event"] for event in events] == ["conversation", "delta", "done"]
    assert "模拟订单" in events[1]["text"]
    assert all(order_id in events[1]["text"] for order_id in ("1001", "1002", "1003"))
    assert len(graph_responses["requests"]) == 1
    assert fake_repository.messages[9001][-1].content == events[1]["text"]


@pytest.mark.anyio
async def test_business_agent_receives_resolved_order_without_changing_user_message(
    chat_client, graph_responses, fake_repository,
):
    reply_responses(graph_responses, "订单 1002 运输中。")
    await chat_client.post("/api/chat", json={"user_id": "u", "message": "查询订单1002"})
    graph_responses["items"] = [
        {"content": "订单1002的物流到哪了？"},
        {"content": '{"intent":"物流","confidence":0.95,"order_query":"direct"}'},
        {"tool_calls": [tool_call("query_order", {"order_id": "1002"}, "known-order")]},
        {"content": "模拟订单 1002 运输中。"},
    ]
    response = await chat_client.post("/api/chat", json={
        "user_id": "u", "conversation_id": 9001, "message": "这单到哪了？",
    })

    assert read_events(response.text)[-1]["event"] == "done"
    assert graph_responses["requests"][-2]["messages"][-1]["content"] == "订单1002的物流到哪了？"
    assert [row.content for row in fake_repository.messages[9001] if row.role == "user"] == [
        "查询订单1002", "这单到哪了？",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize('question', ['订单1009我要退款', '订单10020我要退款'])
async def test_refund_with_unknown_order_still_requests_selection(chat_client, graph_responses, question):
    graph_responses['items'] = [{'content':'{"intent":"退款退货","confidence":0.95}'}]
    response = await chat_client.post('/api/chat', json={'user_id':'u', 'message':question})
    assert read_events(response.text)[-1]['event'] == 'interrupt'


@pytest.mark.anyio
async def test_refund_followups_use_coref_order_until_user_changes_it(
    monkeypatch, chat_client, graph_responses, fake_repository, order_repositories,
):
    hit = {'id':7, 'questions':'已发货订单能否退款', 'answer':'可拒收后申请退款', 'source_file':'FAQ.md'}
    search = AsyncMock(return_value=retrieval.RetrievalResult([hit], 'matched', .9, .3, [hit]))
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', search)
    pending = await pause_order(chat_client, graph_responses)
    graph_responses['items'] = [{'content':'订单1002运输中，请说明退款原因。'}]
    await chat_client.post('/api/chat/resume', json={
        'user_id':'u', 'conversation_id':9001, 'interrupt_id':pending['interrupt_id'], 'order_id':'1002',
    })

    graph_responses['items'] = [
        {'content':'订单1002申请退款，原因是不想要了'},
        {'content':'{"intent":"退款退货","confidence":0.95}'},
        {'content':'订单1002可以拒收后申请退款，您是否选择拒收？[1]'},
    ]
    response = await chat_client.post('/api/chat', json={
        'user_id':'u', 'conversation_id':9001, 'message':'不想要了',
    })
    assert read_events(response.text)[-1]['event'] == 'done'
    assert not any(event['event'] in ('interrupt', 'order_selected') for event in read_events(response.text))

    graph_responses['items'] = [
        {'content':'订单1002不想要了，选择直接拒收并申请退款'},
        {'content':'{"intent":"退款退货","confidence":0.95}'},
        {'content':'', 'tool_calls':[tool_call('show_ticket_form', {}, 'ticket')]},
        {'content':'请点击申请按钮填写表单，订单1002已预填。[1]'},
    ]
    response = await chat_client.post('/api/chat', json={
        'user_id':'u', 'conversation_id':9001, 'message':'直接拒收吧',
    })
    events = read_events(response.text)
    assert [event['event'] for event in events] == ['conversation', 'citations', 'tool', 'delta', 'actions', 'done']
    assert events[-2]['items'][0]['draft']['order_id'] == '1002'
    assert all(json.loads(call.kwargs['context'])['order_id'] == '1002' for call in search.call_args_list)
    choices = [message for message in fake_repository.messages[9001]
               if message.role == 'user' and message.content.startswith('已选择模拟订单')]
    assert len(choices) == 1

    graph_responses['items'] = [
        {'content':'我要改为订单1001申请退款'},
        {'content':'{"intent":"退款退货","confidence":0.95}'},
        {'content':'已改为订单1001，请说明退款原因。'},
    ]
    response = await chat_client.post('/api/chat', json={
        'user_id':'u', 'conversation_id':9001, 'message':'改为订单1001退款',
    })
    assert read_events(response.text)[-1]['event'] == 'done'
    assert json.loads(search.call_args.kwargs['context'])['order_id'] == '1001'

    graph_responses['items'] = [{'content':'重新选择一笔订单申请退款'},
                               {'content':'{"intent":"退款退货","confidence":0.95}'}]
    response = await chat_client.post('/api/chat', json={
        'user_id':'u', 'conversation_id':9001, 'message':'换一单',
    })
    assert read_events(response.text)[-1]['event'] == 'interrupt'


@pytest.mark.anyio
@pytest.mark.parametrize('intent', ['退款退货', '售后'])
async def test_resume_uses_selected_order_and_skips_classification(monkeypatch, chat_client, graph_responses, fake_repository, order_repositories, intent, graph_model, tool_specs):
    hit = {'id':7,'questions':'售后规则','answer':'需核实原因','source_file':'售后.md','section_path':'规则'}
    search = AsyncMock(return_value=retrieval.RetrievalResult([hit],'matched',.9,.3,[hit]))
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', search)
    pending = await pause_order(chat_client, graph_responses, intent)
    order = pending['orders'][0]
    graph_responses['items'] = [{'content':'这是模拟订单，请补充问题原因。[1]'}]
    response = await chat_client.post('/api/chat/resume', json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':order['order_id'],
    })
    events = read_events(response.text)
    assert [e['event'] for e in events] == ['conversation','order_selected','citations','delta','done']
    assert events[1]['order'] == order
    assert len(graph_responses['requests']) == 2
    assert json.loads(search.call_args.kwargs['context']) == order
    assert search.call_args.args == ('这单需要售后处理',)
    assert [m.role for m in fake_repository.messages[9001]] == ['user','user','assistant']
    assert fake_repository.messages[9001][-1].reply_context["turn_id"] == fake_repository.messages[9001][0].id
    assert order['order_id'] in fake_repository.messages[9001][1].content
    assert 'original_question' in str(graph_responses['requests'][-1]['messages'])
    assert order['order_id'] in str(graph_responses['requests'][-1]['messages'])
    graph = build_graph(graph_model, checkpointer=chat_service.checkpointer, specs=tool_specs)
    snapshot = await graph.aget_state(chat_service._config(9001))
    users = [m for m in snapshot.values['messages'] if isinstance(m, HumanMessage)]
    assert [(m.id, m.content) for m in users] == [
        ('db-1', fake_repository.messages[9001][0].content),
        ('db-2', fake_repository.messages[9001][1].content),
    ]
    duplicate = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':order['order_id'],
    })
    assert '已失效' in duplicate.text
    assert len(fake_repository.messages[9001]) == 3


@pytest.mark.anyio
async def test_invalid_order_or_owner_does_not_consume_pause(chat_client, graph_responses, fake_repository, order_repositories):
    pending = await pause_order(chat_client, graph_responses)
    invalid = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':'not-in-list',
    })
    assert '当前列表' in invalid.text
    wrong_owner = await chat_client.post('/api/chat/resume',json={
        'user_id':'other','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id'],
    })
    assert '无法访问' in wrong_owner.text
    stale_card = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':'old-card','order_id':pending['orders'][0]['order_id'],
    })
    assert '已失效' in stale_card.text
    new_text = await chat_client.post('/api/chat',json={'user_id':'u','conversation_id':9001,'message':'随便选一个'})
    assert '先选择订单' in new_text.text
    assert '新对话' in new_text.text
    assert len(fake_repository.messages[9001]) == 1
    assert len(graph_responses['requests']) == 1


@pytest.mark.anyio
@pytest.mark.parametrize('intent,ticket_type', [('退款退货','退款'), ('售后','售后')])
async def test_refund_agent_offers_ticket_form_and_finishes_without_creating(
    monkeypatch, chat_client, graph_responses, fake_repository, order_repositories, intent, ticket_type,
):
    hit = {'id':7, 'questions':'质量问题售后', 'answer':'确认质量问题可申请处理', 'source_file':'售后.md'}
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', AsyncMock(return_value=
        retrieval.RetrievalResult([hit], 'matched', .9, .3, [hit])))
    create = AsyncMock()
    monkeypatch.setattr(conversation_repository, 'create_ticket', create)
    pending = await pause_order(chat_client, graph_responses, intent)
    graph_responses['items'] = [{'content':'', 'tool_calls':[tool_call('show_ticket_form', {}, 'ticket')]},
                               {'content':'可以提交申请，请点击下方按钮。[1]'}]
    response = await chat_client.post('/api/chat/resume', json={
        'user_id':'u', 'conversation_id':9001, 'interrupt_id':pending['interrupt_id'], 'order_id':'1001',
    })
    events = read_events(response.text)
    assert [e['event'] for e in events] == ['conversation','order_selected','citations','tool','delta','actions','done']
    assert events[-2]['items'] == [{'type':'create_ticket','draft':{
        'ticket_type':ticket_type, 'order_id':'1001', 'description':'这单需要售后处理',
    }}]
    assert all('show_ticket_form' in {tool['function']['name'] for tool in req['tools']}
               for req in graph_responses['requests'][1:])
    assert fake_repository.messages[9001][-1].role == 'assistant'
    assert [m.role for m in fake_repository.messages[9001]] == ['user','user','assistant','tool','assistant']
    create.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('answer,status', [('该情形政策不支持申请。','matched'),
    ('缺少是否人为损坏的信息，需要您补充。','matched'), ('政策依据不足，暂时无法确认。','no_hit')])
async def test_refund_reply_without_ticket_call_has_no_application_action(
    monkeypatch, chat_client, graph_responses, order_repositories, answer, status,
):
    hit = {'id':7, 'questions':'售后政策', 'answer':'依具体条件处理', 'source_file':'售后.md'}
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', AsyncMock(return_value=
        retrieval.RetrievalResult([hit] if status == 'matched' else [], status, .9, .3, [])))
    pending = await pause_order(chat_client, graph_responses)
    graph_responses['items'] = [{'content':answer}]
    response = await chat_client.post('/api/chat/resume', json={
        'user_id':'u', 'conversation_id':9001, 'interrupt_id':pending['interrupt_id'], 'order_id':'1001',
    })
    events = read_events(response.text)
    assert events[-1]['event'] == 'done'
    assert not any(e['event'] in ('actions', 'interrupt') for e in events)


@pytest.mark.anyio
@pytest.mark.parametrize('intent,status', [('退款退货', 'no_hit'), ('售后', 'low_score')])
async def test_agent_can_offer_handoff_without_refund_policy(
    monkeypatch, chat_client, graph_responses, order_repositories, intent, status,
):
    monkeypatch.setattr(retrieval, 'search_knowledge_multi_query', AsyncMock(return_value=
        retrieval.RetrievalResult([], status, None, .3, [])))
    pending = await pause_order(chat_client, graph_responses, intent)
    graph_responses['items'] = [
        {'content':'', 'tool_calls':[tool_call('transfer_human', {}, 'handoff')]},
        {'content':'当前政策依据不足，您可以点击下方按钮联系人工客服核实。'},
    ]
    response = await chat_client.post('/api/chat/resume', json={
        'user_id':'u', 'conversation_id':9001, 'interrupt_id':pending['interrupt_id'], 'order_id':'1001',
    })
    events = read_events(response.text)
    assert events[-2] == {'event':'actions', 'items':[{'type':'transfer_human'}]}
    assert events[-1]['event'] == 'done'
    assert all('transfer_human' in {tool['function']['name'] for tool in req['tools']}
               for req in graph_responses['requests'][1:])


@pytest.mark.anyio
@pytest.mark.parametrize('intent', ['商品咨询', '订单', '物流'])
async def test_other_agent_paths_can_offer_handoff(
    monkeypatch, chat_client, graph_responses, intent,
):
    hit = {'id':7, 'questions':'客服规则', 'answer':'特殊情况需要人工核实', 'source_file':'规则.md'}
    monkeypatch.setattr(retrieval, 'search_knowledge_with_expansion', AsyncMock(return_value=
        retrieval.RetrievalResult([hit], 'matched', .9, .3, [hit])))
    graph_responses['items'] = [
        {'content':json.dumps({'intent':intent, 'confidence':.95}, ensure_ascii=False)},
        {'content':'', 'tool_calls':[tool_call('transfer_human', {}, 'handoff')]},
        {'content':'这项要求需要人工核实，您可以点击下方转人工按钮。'},
    ]
    if intent == "商品咨询":
        graph_responses["items"].insert(1, {"content": '{"useful":true,"reason":"规则明确需要人工核实"}'})
    response = await chat_client.post('/api/chat', json={'user_id':'u', 'message':'请帮我处理这个特殊情况'})
    events = read_events(response.text)
    assert events[-2] == {'event':'actions', 'items':[{'type':'transfer_human'}]}
    assert events[-1]['event'] == 'done'
    assert "这项要求需要人工核实" in "".join(event["text"] for event in events if event["event"] == "delta")
    assert not any(event['event'] == 'interrupt' for event in events)


@pytest.mark.anyio
async def test_expired_pause_cannot_be_resumed(monkeypatch, chat_client, graph_responses, order_repositories):
    from datetime import timedelta
    monkeypatch.setattr('app.graph.nodes.fetch_order.ORDER_SELECTION_TIMEOUT',timedelta(seconds=-1))
    pending = await pause_order(chat_client, graph_responses)
    response = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id'],
    })
    assert '已失效' in response.text
    assert await chat_service.checkpointer.aget_tuple({'configurable':{'thread_id':'conversation:9001'}}) is None


@pytest.mark.anyio
async def test_weak_refund_evidence_still_reaches_agent(monkeypatch, chat_client, graph_responses, order_repositories):
    monkeypatch.setattr(retrieval,'search_knowledge_multi_query',AsyncMock(return_value=
        retrieval.RetrievalResult([], 'low_score', .2, .3, [])))
    pending = await pause_order(chat_client, graph_responses)
    graph_responses['items'] = [{'content':'政策依据不足，暂时无法确认，请补充具体问题。'}]
    response = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id'],
    })
    events = read_events(response.text)
    assert events[-1]['event'] == 'done'
    assert not any(e['event']=='actions' for e in events)
    assert 'low_score' in str(graph_responses['requests'][-1]['messages'])
    assert '政策依据不足' in response.text


@pytest.mark.anyio
async def test_two_resume_requests_only_advance_once(monkeypatch, chat_client, graph_responses, fake_repository, order_repositories):
    monkeypatch.setattr(retrieval,'search_knowledge_multi_query',AsyncMock(return_value=
        retrieval.RetrievalResult([], 'no_hit', None, .3, [])))
    pending = await pause_order(chat_client, graph_responses)
    graph_responses.update(items=[{'content':'请补充具体原因。'}], started=asyncio.Event(), pause=asyncio.Event())
    data = {'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id']}
    first = asyncio.create_task(chat_client.post('/api/chat/resume',json=data))
    try:
        await asyncio.wait_for(graph_responses['started'].wait(), 2)
        duplicate = await chat_client.post('/api/chat/resume',json=data)
        assert '正在处理' in duplicate.text
    finally:
        graph_responses['pause'].set()
    response = await first
    assert read_events(response.text)[-1]['event'] == 'done'
    assert len(fake_repository.messages[9001]) == 3
    assert not chat_service._active_threads


@pytest.mark.anyio
async def test_close_after_interrupt_keeps_checkpoint(graph_model, graph_responses, fake_repository):
    graph_responses['items'] = [{'content':'{"intent":"售后","confidence":0.95}'}]
    async with aclosing(stream_chat('u',9001,'需要维修',graph_model)) as events:
        assert (await anext(events))['event'] == 'conversation'
        assert (await anext(events))['event'] == 'interrupt'
    snapshot = await chat_service.checkpointer.aget_tuple({'configurable':{'thread_id':'conversation:9001'}})
    assert snapshot is not None
    assert not chat_service._active_threads


@pytest.mark.anyio
async def test_resume_retrieval_error_discards_half_run(monkeypatch, chat_client, graph_responses, fake_repository, order_repositories):
    monkeypatch.setattr(retrieval,'search_knowledge_multi_query',AsyncMock(side_effect=ConnectionError('private upstream')))
    pending = await pause_order(chat_client, graph_responses)
    response = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id'],
    })
    assert 'event: error' in response.text
    assert 'private upstream' not in response.text
    assert not any(e['event']=='done' for e in read_events(response.text))
    assert [m.role for m in fake_repository.messages[9001]] == ['user','user']
    assert await chat_service.checkpointer.aget_tuple({'configurable':{'thread_id':'conversation:9001'}}) is None


@pytest.mark.anyio
async def test_fixed_order_list_matches_query_tool():
    from app.tools.builtin.orders import MOCK_ORDERS, query_order
    for order in MOCK_ORDERS:
        assert await query_order.ainvoke({'order_id': order['order_id']}) == order


@pytest.mark.anyio
async def test_memory_reset_cannot_resume_old_order(chat_client, graph_responses, monkeypatch, order_repositories):
    pending = await pause_order(chat_client, graph_responses)
    monkeypatch.setattr(chat_service,'checkpointer',InMemorySaver())
    result = await chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id'],
    })
    assert '已失效' in result.text


@pytest.mark.anyio
async def test_resume_execution_timeout_cleans_checkpoint(monkeypatch, chat_client, graph_responses, order_repositories):
    pending = await pause_order(chat_client, graph_responses)
    monkeypatch.setattr(retrieval,'search_knowledge_multi_query',AsyncMock(return_value=
        retrieval.RetrievalResult([], 'no_hit', None, .3, [])))
    monkeypatch.setattr(chat_service.settings,'chat_run_timeout',.02,raising=False)
    graph_responses.update(pause=asyncio.Event(),started=asyncio.Event())
    response = await asyncio.wait_for(chat_client.post('/api/chat/resume',json={
        'user_id':'u','conversation_id':9001,'interrupt_id':pending['interrupt_id'],'order_id':pending['orders'][0]['order_id'],
    }),timeout=2)
    assert 'event: error' in response.text
    assert not any(e['event']=='done' for e in read_events(response.text))
    assert await chat_service.checkpointer.aget_tuple({'configurable':{'thread_id':'conversation:9001'}}) is None
    assert not chat_service._active_threads
