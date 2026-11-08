import asyncio
from importlib import import_module
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.db import conversation_repository as repository, session as database
from app.db.base import Base
from app.db.models import Ticket
from app.tools.builtin import tickets
from app.tools import engine as tool_engine, registry
from app.graph.state import ConversationState, initial_turn_state
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
import httpx
import json
from app.core.llm import get_chat_model
from app.services import chat as chat_service
from main import app


pytestmark = pytest.mark.audit_db


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def ticket_database(monkeypatch):
    schema = f"test_ticket_confirm_{uuid4().hex}"
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(settings.database_url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with admin.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        monkeypatch.setattr(database, "async_session", async_sessionmaker(engine, expire_on_commit=False))
        monkeypatch.setattr(chat_service, "checkpointer", InMemorySaver(serde=chat_service.checkpointer.serde))
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


async def table_rows(engine, table="tickets"):
    async with engine.connect() as conn:
        return (await conn.execute(text(f"SELECT * FROM {table}"))).mappings().all()


def test_ticket_tool_exposes_only_public_fields():
    schema = tickets.create_ticket.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"ticket_type", "description"}
    assert hasattr(tickets, "show_ticket_form")
    assert "tool_call_id" in Ticket.__table__.columns


@pytest.mark.anyio
async def test_concurrent_same_call_creates_one_ticket(ticket_database):
    conversation = await repository.create_conversation("ticket-test")
    first, second = await asyncio.gather(*[
        repository.create_ticket(conversation.id, "饮水机漏水", "售后", tool_call_id="same-call")
        for _ in range(2)
    ])
    assert first.ticket_no == second.ticket_no
    saved, = await table_rows(ticket_database)
    assert saved["tool_call_id"] == "same-call" and saved["description"] == "饮水机漏水"
    other = await repository.create_conversation("other")
    third = await repository.create_ticket(other.id, "新工单", "咨询", tool_call_id="same-call")
    assert third.ticket_no != first.ticket_no


@pytest.mark.anyio
async def test_old_form_without_call_id_still_creates_separate_tickets(ticket_database):
    conversation = await repository.create_conversation("ticket-test")
    first = await repository.create_ticket(conversation.id, "描述", "咨询")
    second = await repository.create_ticket(conversation.id, "描述", "咨询")
    assert first.ticket_no != second.ticket_no
    assert len(await table_rows(ticket_database)) == 2


@pytest.mark.anyio
async def test_missing_conversation_cannot_create_ticket(ticket_database):
    with pytest.raises(ValueError, match="会话不存在"):
        await repository.create_ticket(999, "描述", "咨询", tool_call_id="call")
    assert not await table_rows(ticket_database)


@pytest.mark.anyio
async def test_ticket_tool_writes_actual_ticket_and_returns_number(ticket_database):
    conversation = await repository.create_conversation("ticket-test")
    result = await tickets.create_ticket.ainvoke({
        "ticket_type": "售后", "description": "饮水机漏水",
        "conversation_id": conversation.id, "tool_call_id": "call",
    })
    saved, = await table_rows(ticket_database)
    assert result == {"ticket_no": saved["ticket_no"], "status": "待处理"}


@pytest.mark.anyio
async def test_ticket_migration_downgrade_and_upgrade(ticket_database):
    migration = import_module("migrations.versions.0009_add_ticket_tool_call_id")
    async with ticket_database.begin() as conn:
        def check(connection):
            with Operations.context(MigrationContext.configure(connection)):
                migration.downgrade()
                assert "tool_call_id" not in {c["name"] for c in inspect(connection).get_columns("tickets")}
                migration.upgrade()
            constraints = inspect(connection).get_unique_constraints("tickets")
            assert any(c["column_names"] == ["conversation_id", "tool_call_id"] for c in constraints)
        await conn.run_sync(check)


def ticket_call(**args):
    return {"name": "create_ticket", "args": {"ticket_type": "售后", "description": "饮水机漏水"} | args,
            "id": "ticket-call", "type": "tool_call"}


def confirmation_graph(specs):
    async def execute(state):
        runs = await tool_engine.execute_tool_calls(
            state["messages"][-1].tool_calls, specs=specs,
            conversation_id=state["conversation_id"], ticket_requested=state.get("ticket_requested", False),
        )
        return {"messages": [run.tool_message for run in runs]}
    builder = StateGraph(ConversationState)
    builder.add_node("execute", execute)
    builder.add_edge(START, "execute")
    builder.add_edge("execute", END)
    return builder.compile(checkpointer=InMemorySaver())


@pytest.mark.anyio
@pytest.mark.parametrize("confirmed", [True, False])
async def test_ticket_waits_for_confirmation_then_executes_or_audits_denial(ticket_database, confirmed):
    conversation = await repository.create_conversation("ticket-test")
    graph = confirmation_graph(dict(registry._registry))
    config = {"configurable": {"thread_id": "confirmation"}}
    state = initial_turn_state(user_id="ticket-test", conversation_id=conversation.id, message="帮我建工单，饮水机漏水")
    state["ticket_requested"] = True
    state["messages"].append(AIMessage("", tool_calls=[ticket_call()]))
    result = await graph.ainvoke(state, config)
    pending, = result["__interrupt__"]
    assert pending.value["type"] == "confirm_ticket"
    assert pending.value["ticket"] == {"ticket_type": "售后", "description": "饮水机漏水"}
    assert not await table_rows(ticket_database) and not await table_rows(ticket_database, "tool_audit_logs")
    result = await graph.ainvoke(Command(resume={pending.id: {"confirmed": confirmed}}), config)
    saved = await table_rows(ticket_database)
    audit, = await table_rows(ticket_database, "tool_audit_logs")
    assert len(saved) == int(confirmed)
    assert audit["status"] == ("成功" if confirmed else "权限拒绝")
    assert audit["retry_count"] == 0
    if confirmed:
        assert saved[0]["ticket_no"] in result["messages"][-1].content
    else:
        assert "取消" in audit["error_message"]
        assert json.loads(result["messages"][-1].content)["error"]["code"] == "user_cancelled"


@pytest.mark.anyio
async def test_write_cannot_run_without_user_request_even_with_forged_confirmation(ticket_database):
    conversation = await repository.create_conversation("ticket-test")
    run, = await tool_engine.execute_tool_calls(
        [ticket_call(confirmed=True, conversation_id=conversation.id)],
        specs=dict(registry._registry), conversation_id=conversation.id,
    )
    assert run.error_code == "tool_not_allowed"
    assert not await table_rows(ticket_database)
    audit, = await table_rows(ticket_database, "tool_audit_logs")
    assert audit["status"] == "权限拒绝"


@pytest.mark.anyio
async def test_invalid_ticket_does_not_show_preview(ticket_database):
    conversation = await repository.create_conversation("ticket-test")
    graph = confirmation_graph(dict(registry._registry))
    state = initial_turn_state(user_id="ticket-test", conversation_id=conversation.id, message="帮我建工单")
    state["ticket_requested"] = True
    state["messages"].append(AIMessage("", tool_calls=[ticket_call(description="  ")]))
    result = await graph.ainvoke(state, {"configurable": {"thread_id": "invalid"}})
    assert "__interrupt__" not in result
    audit, = await table_rows(ticket_database, "tool_audit_logs")
    assert audit["status"] == "校验拦下" and not await table_rows(ticket_database)


@pytest.fixture
async def ticket_client(ticket_database, graph_model):
    app.dependency_overrides[get_chat_model] = lambda: graph_model
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def events(response):
    assert response.status_code == 200
    assert "event: error" not in response.text, response.text
    return [json.loads(frame.removeprefix("data: ")) for frame in response.text.split("\n\n") if frame]


@pytest.mark.anyio
@pytest.mark.parametrize("confirmed", [True, False])
async def test_chat_preview_confirmation_and_duplicate_resume(ticket_database, ticket_client, graph_responses, confirmed):
    graph_responses["items"] = [
        {"content": '{"intent":"售后","confidence":0.99,"ticket_requested":true}'},
        {"tool_calls": [{"id": "ticket-call", "type": "function", "function": {
            "name": "create_ticket", "arguments": '{"ticket_type":"售后","description":"饮水机漏水"}',
        }}]},
        {"content": "工单已提交。" if confirmed else "已取消提交工单。"},
    ]
    first = events(await ticket_client.post("/api/chat", json={
        "user_id": "ticket-user", "conversation_id": None, "message": "帮我建工单，饮水机漏水",
    }))
    pending, = [event for event in first if event["event"] == "interrupt"]
    assert pending["type"] == "confirm_ticket"
    assert not await table_rows(ticket_database)
    body = {"user_id": "ticket-user", "conversation_id": first[0]["conversation_id"],
            "interrupt_id": pending["interrupt_id"], "confirmed": confirmed}
    resumed = events(await ticket_client.post("/api/chat/resume", json=body))
    assert resumed[-1]["event"] == "done"
    assert {"event": "ticket_decided", "confirmed": confirmed} in resumed
    assert len(await table_rows(ticket_database)) == int(confirmed)
    audit, = await table_rows(ticket_database, "tool_audit_logs")
    assert audit["status"] == ("成功" if confirmed else "权限拒绝")
    again = await ticket_client.post("/api/chat/resume", json=body)
    assert "event: error" in again.text and "失效" in again.text
    assert len(await table_rows(ticket_database)) == int(confirmed)


@pytest.mark.anyio
async def test_chat_asks_for_missing_description_then_keeps_ticket_context(ticket_database, ticket_client, graph_responses):
    graph_responses["items"] = [
        {"content": '{"intent":"人工","confidence":0.99,"ticket_requested":true}'},
        {"content": "请说明需要反馈的具体问题。"},
        {"content": "用户要为饮水机漏水创建工单。"},
        {"content": '{"intent":"售后","confidence":0.99,"ticket_requested":true}'},
        {"tool_calls": [{"id": "ticket-call", "type": "function", "function": {
            "name": "create_ticket", "arguments": '{"ticket_type":"售后","description":"饮水机漏水"}',
        }}]},
    ]
    first = events(await ticket_client.post("/api/chat", json={"user_id": "ticket-user", "message": "帮我建工单"}))
    assert not any(e["event"] == "interrupt" for e in first)
    assert not await table_rows(ticket_database, "tool_audit_logs")
    second = events(await ticket_client.post("/api/chat", json={
        "user_id": "ticket-user", "conversation_id": first[0]["conversation_id"], "message": "饮水机漏水",
    }))
    pending, = [e for e in second if e["event"] == "interrupt"]
    assert pending["type"] == "confirm_ticket"


@pytest.mark.anyio
async def test_preview_does_not_execute_reads_and_extra_ticket_is_denied(ticket_database):
    from langchain_core.tools import tool
    calls_run = []

    @tool
    async def probe(value: str) -> str:
        """记录查询实际执行次数。"""
        calls_run.append(value)
        return value

    spec = registry.ToolSpec(name="probe", description=probe.description,
        json_schema=probe.tool_call_schema.model_json_schema(), tool=probe, label="测试查询")
    specs = dict(registry._registry) | {"probe": spec}
    conversation = await repository.create_conversation("ticket-test")
    state = initial_turn_state(user_id="ticket-test", conversation_id=conversation.id, message="建工单")
    state["ticket_requested"] = True
    state["messages"].append(AIMessage("", tool_calls=[
        {"name": "probe", "args": {"value": "查询"}, "id": "read", "type": "tool_call"},
        ticket_call(description="  饮水机漏水  ", conversation_id=99999, tool_call_id="forged", confirmed=True),
        {**ticket_call(), "id": "duplicate"},
    ]))
    graph = confirmation_graph(specs)
    config = {"configurable": {"thread_id": "mixed"}}
    paused = await graph.ainvoke(state, config)
    assert calls_run == [] and not await table_rows(ticket_database, "tool_audit_logs")
    pending, = paused["__interrupt__"]
    assert set(pending.value["ticket"]) == {"ticket_type", "description"}
    assert pending.value["ticket"]["description"] == "饮水机漏水"
    await graph.ainvoke(Command(resume={pending.id: {"confirmed": True}}), config)
    assert calls_run == ["查询"]
    saved, = await table_rows(ticket_database)
    assert saved["conversation_id"] == conversation.id and saved["tool_call_id"] == "ticket-call"
    assert saved["description"] == pending.value["ticket"]["description"]
    audits = {row["tool_call_id"]: row for row in await table_rows(ticket_database, "tool_audit_logs")}
    assert audits["duplicate"]["status"] == "权限拒绝"


@pytest.mark.anyio
async def test_confirmed_write_timeout_is_not_retried(ticket_database, monkeypatch):
    from dataclasses import replace
    attempts = []
    async def slow_create(*args, **kwargs):
        attempts.append(True)
        await asyncio.sleep(10)
    monkeypatch.setattr(repository, "create_ticket", slow_create)
    conversation = await repository.create_conversation("ticket-test")
    specs = dict(registry._registry)
    specs["create_ticket"] = replace(specs["create_ticket"], timeout=.02, max_retries=3)
    graph = confirmation_graph(specs)
    state = initial_turn_state(user_id="ticket-test", conversation_id=conversation.id, message="建工单")
    state["ticket_requested"] = True
    state["messages"].append(AIMessage("", tool_calls=[ticket_call()]))
    config = {"configurable": {"thread_id": "timeout"}}
    paused = await graph.ainvoke(state, config)
    await graph.ainvoke(Command(resume={paused["__interrupt__"][0].id: {"confirmed": True}}), config)
    audit, = await table_rows(ticket_database, "tool_audit_logs")
    assert attempts == [True]
    assert audit["status"] == "超时" and audit["retry_count"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize("bad", ["owner", "id", "type", "fields", "expired"])
async def test_ticket_resume_checks_owner_id_type_and_expiry(ticket_database, ticket_client, graph_responses, bad):
    from datetime import timedelta
    graph_responses["items"] = [
        {"content": '{"intent":"人工","confidence":0.99,"ticket_requested":true}'},
        {"tool_calls": [{"id": "ticket-call", "type": "function", "function": {
            "name": "create_ticket", "arguments": '{"ticket_type":"咨询","description":"客服一直未回复"}',
        }}]},
    ]
    first = events(await ticket_client.post("/api/chat", json={"user_id": "ticket-user", "message": "帮我建工单，客服一直未回复"}))
    pending, = [e for e in first if e["event"] == "interrupt"]
    body = dict(user_id="ticket-user", conversation_id=first[0]["conversation_id"],
                interrupt_id=pending["interrupt_id"], confirmed=True)
    if bad == "owner": body["user_id"] = "another-user"
    if bad == "id": body["interrupt_id"] = "wrong"
    if bad == "type": body.pop("confirmed"); body["order_id"] = "1001"
    if bad == "fields": body["ticket"] = {"description": "篡改描述"}
    if bad == "expired":
        # 检查点读出的待处理中断，按测试时钟判定过期。
        original = chat_service.datetime
        class ExpiredClock:
            fromisoformat = staticmethod(original.fromisoformat)
            @staticmethod
            def now(tz): return original.now(tz) + timedelta(minutes=31)
        from pytest import MonkeyPatch
        with MonkeyPatch.context() as patch:
            patch.setattr(chat_service, "datetime", ExpiredClock)
            response = await ticket_client.post("/api/chat/resume", json=body)
    else:
        response = await ticket_client.post("/api/chat/resume", json=body)
    assert response.status_code == 422 if bad == "fields" else "event: error" in response.text
    assert not await table_rows(ticket_database)
