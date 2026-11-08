import asyncio
import json
from dataclasses import replace
from importlib import import_module
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from langchain_core.tools import tool
from langchain_core.messages import AIMessage

from app.common.config import settings
from app.db import models, session as database
from app.tools import engine, registry
from app.graph.nodes.agent_tools import agent_tools
from app.graph.state import initial_turn_state


pytestmark = pytest.mark.audit_db


@pytest.fixture
def anyio_backend():
    return "asyncio"


def migrate(connection, direction="upgrade"):
    migration = import_module("migrations.versions.0008_create_tool_audit_logs")
    with Operations.context(MigrationContext.configure(connection)):
        getattr(migration, direction)()


@pytest.fixture
async def audit_database(monkeypatch):
    # 每个用例独立建表，允许真实提交及跨连接查询，退出后删除。
    schema = f"test_tool_audit_{uuid4().hex}"
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(settings.database_url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.run_sync(migrate)
        monkeypatch.setattr(database, "async_session", async_sessionmaker(engine, expire_on_commit=False))
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


def values(**overrides):
    return dict(
        conversation_id=999, tool_call_id="call-1", tool_name="query_warranty",
        tool_source="mcp", mcp_server="aftersales", arguments={"order_id": "1001", "备注": "中文"},
        result_summary='{"状态":"在保"}', status="成功", error_message=None,
        retry_count=0, duration_ms=12,
    ) | overrides


async def rows(engine):
    async with engine.connect() as connection:
        return (await connection.execute(text("SELECT * FROM tool_audit_logs ORDER BY id"))).mappings().all()


def test_audit_model_has_no_foreign_keys():
    assert hasattr(models, "ToolAuditLog"), "需要审计模型"
    assert not models.ToolAuditLog.__table__.foreign_keys


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["成功", "失败", "超时", "校验拦下", "权限拒绝"])
async def test_repository_commits_audit_with_optional_or_unknown_conversation(audit_database, status):
    from app.db.tool_audit_repository import add_call
    for cid in (None, 999):
        await add_call(**values(status=status, conversation_id=cid))
    saved = await rows(audit_database)
    assert len(saved) == 2
    for row, cid in zip(saved, (None, 999)):
        assert {key: row[key] for key in values()} == values(status=status, conversation_id=cid)
        assert row["created_at"].utcoffset() is not None
    assert saved[0]["id"] != saved[1]["id"]


@pytest.mark.anyio
async def test_write_denial_and_missing_record_are_audited_distinctly(audit_database):
    from langchain_core.tools import tool

    @tool
    async def blocked(value: str) -> str:
        """外部写工具不能实际执行。"""
        pytest.fail("外部写工具不应执行")

    specs = dict(registry._registry)
    specs["blocked"] = registry.ToolSpec(
        name="blocked", description=blocked.description,
        json_schema=blocked.tool_call_schema.model_json_schema(), tool=blocked, label="外部写操作",
        permission="write", source="mcp", mcp_server="aftersales",
    )
    await engine.execute_tool_calls([
        {"name": "blocked", "args": {"value": "测试"}, "id": "denied", "type": "tool_call"},
        {"name": "query_order", "args": {"order_id": "9999"}, "id": "not-found", "type": "tool_call"},
    ], specs=specs, conversation_id=999)
    saved = {row["tool_call_id"]: row for row in await rows(audit_database)}
    assert saved["denied"]["status"] == "权限拒绝"
    assert saved["denied"]["tool_source"] == "mcp" and saved["denied"]["mcp_server"] == "aftersales"
    assert saved["not-found"]["status"] == "成功" and saved["not-found"]["error_message"] is None
    assert json.loads(saved["not-found"]["result_summary"])["found"] is False
    assert all(row["retry_count"] == 0 for row in saved.values())


@pytest.mark.anyio
async def test_repository_truncates_summary_and_error_without_escaping_chinese(audit_database):
    from app.db.tool_audit_repository import add_call
    await add_call(**values(result_summary="结果" * 2000, error_message="错误" * 512))
    saved, = await rows(audit_database)
    assert saved["result_summary"] == "结果" * 1000
    assert saved["error_message"] == "错误" * 256
    assert saved["arguments"]["备注"] == "中文"


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [{"status": "其他"}, {"tool_source": "remote"}, {"retry_count": -1}, {"duration_ms": -1}])
async def test_repository_rolls_back_invalid_row_then_accepts_valid_row(audit_database, bad):
    from app.db.tool_audit_repository import add_call
    with pytest.raises(IntegrityError):
        await add_call(**values(**bad))
    await add_call(**values(tool_source=None, mcp_server=None))
    saved, = await rows(audit_database)
    assert saved["tool_source"] is None and saved["mcp_server"] is None


@pytest.mark.anyio
async def test_audit_survives_separate_business_transaction_rollback(audit_database):
    from app.db.tool_audit_repository import add_call
    async with audit_database.connect() as connection:
        transaction = await connection.begin()
        await connection.execute(text("CREATE TABLE temporary_business (id BIGINT)"))
        await add_call(**values())
        await transaction.rollback()
    assert len(await rows(audit_database)) == 1


@pytest.mark.anyio
async def test_migration_indexes_match_model_and_can_rebuild(audit_database):
    async with audit_database.begin() as connection:
        def check(conn):
            schema = inspect(conn)
            assert not schema.get_foreign_keys("tool_audit_logs")
            assert {i["name"] for i in schema.get_indexes("tool_audit_logs")} == {
                "idx_tool_audit_conversation_id", "idx_tool_audit_tool_name", "idx_tool_audit_status",
            }
            assert {c["name"] for c in schema.get_columns("tool_audit_logs")} == set(models.ToolAuditLog.__table__.columns.keys())
            migrate(conn, "downgrade")
            assert not inspect(conn).has_table("tool_audit_logs")
            migrate(conn)
        await connection.run_sync(check)
    assert await rows(audit_database) == []


def call(name="probe", args=None, call_id="call-1"):
    return {"name": name, "args": {"value": "中文"} if args is None else args,
            "id": call_id, "type": "tool_call"}


def spec_for(tool, **overrides):
    return registry.ToolSpec(
        name=tool.name, description=tool.description,
        json_schema=tool.tool_call_schema.model_json_schema(), tool=tool, label="测试查询",
        **overrides,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("source,server", [("builtin", None), ("mcp", "aftersales")])
async def test_engine_records_final_result_and_source(audit_database, source, server):
    @tool
    async def probe(value: str) -> dict:
        """返回查询数据。"""
        return {"结果": value}

    spec = spec_for(probe, source=source, mcp_server=server)
    run, = await engine.execute_tool_calls([call()], specs={spec.name: spec}, conversation_id=321)
    saved, = await rows(audit_database)
    assert run.ok
    assert saved["conversation_id"] == 321
    assert saved["tool_call_id"] == run.tool_call_id == "call-1"
    assert saved["tool_name"] == "probe"
    assert saved["tool_source"] == source and saved["mcp_server"] == server
    assert saved["arguments"] == {"value": "中文"}
    assert json.loads(saved["result_summary"]) == {"结果": "中文"}
    assert "中文" in saved["result_summary"]
    assert saved["status"] == "成功" and saved["error_message"] is None
    assert saved["duration_ms"] == run.duration_ms >= 0


@pytest.mark.anyio
async def test_engine_records_invalid_arguments_without_running_tool(audit_database):
    @tool
    async def probe(value: str) -> str:
        """参数校验通过才执行。"""
        pytest.fail("无效参数不应执行工具")

    run, = await engine.execute_tool_calls([call(args={})], specs={"probe": spec_for(probe)})
    saved, = await rows(audit_database)
    assert not run.ok and run.error_code == "invalid_arguments"
    assert saved["status"] == "校验拦下" and saved["retry_count"] == 0
    assert saved["error_message"] == run.error_message
    assert saved["conversation_id"] is None


@pytest.mark.anyio
async def test_engine_records_unknown_tool_without_inventing_source(audit_database):
    run, = await engine.execute_tool_calls([call("missing")], specs={})
    saved, = await rows(audit_database)
    assert saved["status"] == "失败" and saved["tool_name"] == "missing"
    assert saved["tool_source"] is None and saved["mcp_server"] is None
    assert run.error_code == "unknown_tool" and saved["error_message"]


@pytest.mark.anyio
@pytest.mark.parametrize("permission,retries", [("read", 1), ("write", 0)])
async def test_timeout_records_total_attempts_once(audit_database, permission, retries):
    attempts = []

    @tool
    async def probe(value: str) -> str:
        """模拟超时。"""
        attempts.append(value)
        await asyncio.sleep(10)
        return value

    spec = spec_for(probe, permission=permission, timeout=.02)
    run, = await engine.execute_tool_calls([call()], specs={"probe": spec})
    saved, = await rows(audit_database)
    assert not run.ok and run.error_code == ("timeout" if permission == "read" else "tool_not_allowed")
    assert saved["status"] == ("超时" if permission == "read" else "权限拒绝")
    assert saved["retry_count"] == run.retry_count == retries
    assert len(attempts) == (retries + 1 if permission == "read" else 0)
    if permission == "read":
        assert saved["duration_ms"] >= 20 * (retries + 1)


@pytest.mark.anyio
@pytest.mark.parametrize("outcome,retries,status", [("recover", 1, "成功"), ("empty", 0, "成功"), ("fault", 0, "失败")])
async def test_retry_and_business_results_are_recorded_once(audit_database, outcome, retries, status):
    attempts = []

    @tool
    async def probe(value: str) -> dict:
        """模拟查询恢复、空结果和故障。"""
        attempts.append(value)
        if outcome == "recover" and len(attempts) == 1:
            raise ConnectionError("临时断开")
        if outcome == "fault":
            raise RuntimeError("内部故障")
        return {"found": False} if outcome == "empty" else {"结果": value}

    await engine.execute_tool_calls([call()], specs={"probe": spec_for(probe)})
    saved, = await rows(audit_database)
    assert saved["status"] == status and saved["retry_count"] == retries
    assert len(attempts) == retries + 1


@pytest.mark.anyio
async def test_parallel_calls_keep_result_order_and_each_get_one_row(audit_database):
    started = []
    both_started = asyncio.Event()

    @tool
    async def probe(value: str) -> str:
        """等待并发查询都开始。"""
        started.append(value)
        if len(started) == 2:
            both_started.set()
        await both_started.wait()
        return value

    runs = await asyncio.wait_for(engine.execute_tool_calls(
        [call(call_id="first"), call(call_id="second")], specs={"probe": spec_for(probe)},
    ), timeout=2)
    assert [run.tool_call_id for run in runs] == ["first", "second"]
    assert {row["tool_call_id"] for row in await rows(audit_database)} == {"first", "second"}


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["exception", "timeout", "cancel"])
async def test_audit_failure_does_not_replace_tool_result(audit_database, monkeypatch, caplog, failure):
    from app.db import tool_audit_repository
    cancelled = asyncio.Event()

    async def fail_write(**kwargs):
        if failure == "exception":
            raise RuntimeError("数据库内部信息")
        if failure == "cancel":
            raise asyncio.CancelledError()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    monkeypatch.setattr(tool_audit_repository, "add_call", fail_write)
    specs = dict(registry._registry)
    request = [call("query_order", {"order_id": "1001"})]
    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await engine.execute_tool_calls(request, specs=specs)
        return
    run, = await asyncio.wait_for(engine.execute_tool_calls(request, specs=specs), timeout=2)
    assert run.ok and json.loads(run.tool_message.content)["order_id"] == "1001"
    assert "审计写入失败" in caplog.text
    assert "数据库内部信息" not in caplog.text
    if failure == "timeout":
        assert cancelled.is_set()
    assert await rows(audit_database) == []


@pytest.mark.anyio
async def test_graph_records_allowed_denied_unknown_and_invalid_calls_once(audit_database):
    specs = dict(registry._registry)

    @tool
    async def create_ticket(order_id: str) -> str:
        """不应被放行的写工具。"""
        pytest.fail("写操作未获许可，不应执行")

    specs["create_ticket"] = spec_for(create_ticket, permission="write")
    calls = [
        call("query_order", {"order_id": "1001"}, "success"),
        call("create_ticket", {"order_id": "1001"}, "denied"),
        call("missing", {}, "unknown"),
        call("query_order", {}, "invalid"),
    ]
    state = initial_turn_state(user_id="audit", conversation_id=456, message="查订单1001")
    state["messages"].append(AIMessage("", tool_calls=calls))
    update = await agent_tools(state, specs=specs)
    saved = {row["tool_call_id"]: row for row in await rows(audit_database)}
    assert {key: row["status"] for key, row in saved.items()} == {
        "success": "成功", "denied": "权限拒绝", "unknown": "失败", "invalid": "校验拦下",
    }
    assert all(row["conversation_id"] == 456 for row in saved.values())
    assert saved["denied"]["retry_count"] == 0
    assert saved["denied"]["error_message"]
    assert saved["unknown"]["tool_source"] is None
    assert [msg.tool_call_id for msg in update["messages"]] == [call["id"] for call in calls]
    assert [msg.status for msg in update["messages"]] == ["success", "error", "error", "error"]
    assert not update["suggested_actions"]


@pytest.mark.anyio
async def test_existing_ticket_entry_denial_is_audited(audit_database):
    state = initial_turn_state(user_id="audit", conversation_id=456, message="申请退款")
    state["intent"] = "退款退货"
    state["messages"].append(AIMessage("", tool_calls=[call("show_ticket_form", {})]))
    await agent_tools(state, specs=dict(registry._registry))
    saved, = await rows(audit_database)
    assert saved["status"] == "权限拒绝"
    assert "订单或政策证据不足" in saved["error_message"]


@pytest.mark.anyio
async def test_direct_engine_denial_never_executes_tool(audit_database):
    @tool
    async def probe(value: str) -> str:
        """后端规则拒绝的工具。"""
        pytest.fail("拒绝调用不能执行")

    run, = await engine.execute_tool_calls(
        [call()], specs={"probe": spec_for(probe)}, denied_calls={"call-1": "本次调用未获许可"},
    )
    saved, = await rows(audit_database)
    assert run.error_code == "tool_not_allowed"
    assert saved["status"] == "权限拒绝" and saved["error_message"] == "本次调用未获许可"


@pytest.mark.anyio
async def test_builtin_and_both_http_servers_are_audited(audit_database, logistics_server_url, aftersales_server_url, monkeypatch):
    monkeypatch.setattr(settings, "mcp_logistics_url", logistics_server_url)
    monkeypatch.setattr(settings, "mcp_aftersales_url", aftersales_server_url)
    specs = await registry.get_all_specs()
    runs = await engine.execute_tool_calls([
        call("query_order", {"order_id": "1001"}, "order"),
        call("query_logistics", {"tracking_no": "SF635299210266"}, "logistics"),
        call("query_warranty", {"order_id": "1001"}, "warranty"),
        call("query_return_status", {"order_id": "1001"}, "return"),
    ], specs=specs, conversation_id=789)
    saved = await rows(audit_database)
    assert all(run.ok for run in runs) and len(saved) == 4
    assert {(row["tool_name"], row["tool_source"], row["mcp_server"]) for row in saved} == {
        ("query_order", "builtin", None), ("query_logistics", "mcp", "logistics"),
        ("query_warranty", "mcp", "aftersales"), ("query_return_status", "mcp", "aftersales"),
    }
    assert all(row["conversation_id"] == 789 and row["status"] == "成功" for row in saved)


@pytest.mark.anyio
@pytest.mark.parametrize("middle", ["create_ticket", "missing"])
async def test_rejected_call_does_not_split_parallel_queries(audit_database, middle):
    second_started = asyncio.Event()

    @tool
    async def read_a(value: str) -> str:
        """等待第二个查询开始。"""
        await second_started.wait()
        return value

    @tool
    async def read_b(value: str) -> str:
        """与第一个查询同时执行。"""
        second_started.set()
        return value

    specs = {t.name: spec_for(t, timeout=.1, max_retries=0) for t in (read_a, read_b)}
    specs["create_ticket"] = replace(registry._registry["create_ticket"], permission="write")
    calls = [call("read_a", call_id="first"), call(middle, {}, "rejected"), call("read_b", call_id="second")]
    state = initial_turn_state(user_id="audit", conversation_id=None, message="并行查两项")
    state["messages"].append(AIMessage("", tool_calls=calls))
    update = await agent_tools(state, specs=specs)
    assert [msg.tool_call_id for msg in update["messages"]] == ["first", "rejected", "second"]
    assert [msg.status for msg in update["messages"]] == ["success", "error", "success"]
    saved = {row["tool_call_id"]: row["status"] for row in await rows(audit_database)}
    assert saved == {"first": "成功", "rejected": "权限拒绝" if middle == "create_ticket" else "失败", "second": "成功"}
