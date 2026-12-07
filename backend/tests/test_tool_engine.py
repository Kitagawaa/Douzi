import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain.tools import tool
from langchain_core.messages import ToolMessage

from app.tools.engine import ToolRun, execute_tool_calls
from app.tools.registry import ToolSpec


def call(name="probe", args=None):
    return {
        "name": name,
        "args": args or {"value": "x"},
        "id": "call_42",
        "type": "tool_call",
    }


def tool_spec(tool_instance, **overrides) -> ToolSpec:
    """为执行引擎测试创建一个不写入全局注册表的临时工具配置。"""
    values = {
        "name": tool_instance.name,
        "description": tool_instance.description,
        "json_schema": tool_instance.tool_call_schema.model_json_schema(),
        "tool": tool_instance,
        "label": "测试",
    }
    values.update(overrides)
    return ToolSpec(**values)


async def execute_one(tool_call, *, specs) -> ToolRun:
    runs = await execute_tool_calls([tool_call], specs=specs)
    assert len(runs) == 1
    return runs[0]


@pytest.mark.anyio
async def test_success_returns_structured_tool_run(tool_specs) -> None:
    result = await execute_one(
        call("query_order", {"order_id": "1001"}), specs=tool_specs,
    )

    assert result.tool_call_id == "call_42"
    assert result.name == "query_order"
    assert result.ok is True
    assert result.status == "success"
    assert result.retry_count == 0
    assert result.duration_ms >= 0
    assert result.tool_message.tool_call_id == "call_42"
    assert json.loads(result.tool_message.content)["order_id"] == "1001"


@pytest.mark.anyio
async def test_unknown_tool_returns_safe_failure(tool_specs) -> None:
    result = await execute_one(call("missing"), specs=tool_specs)

    assert result.ok is False
    assert result.status == "error"
    assert result.name == "missing"
    assert result.tool_message.tool_call_id == "call_42"
    assert json.loads(result.tool_message.content)["error"]["code"] == "unknown_tool"


@pytest.mark.anyio
async def test_missing_order_is_normal_no_record_result_without_retry(tool_specs):
    result = await execute_one(call("query_order", {"order_id": "9999"}), specs=tool_specs)
    assert result.ok and result.retry_count == 0
    assert json.loads(result.tool_message.content) == {
        "order_id": "9999", "found": False, "message": "未找到该模拟订单。", "is_mock": True,
    }


@pytest.mark.anyio
@pytest.mark.parametrize("failure", [ConnectionError, TimeoutError, ValueError])
async def test_only_transient_failures_are_retried(failure, tool_specs) -> None:
    attempts = []

    @tool
    async def probe(value: str) -> str:
        """Test query."""
        attempts.append(value)
        raise failure("private upstream details")

    tool_specs["probe"] = tool_spec(probe, max_retries=1)

    result = await execute_one(call(), specs=tool_specs)

    expected_retries = 1 if failure in (ConnectionError, TimeoutError) else 0
    assert len(attempts) == expected_retries + 1
    assert result.retry_count == expected_retries
    assert result.ok is False
    assert "private" not in result.tool_message.content


@pytest.mark.anyio
async def test_transient_failure_can_succeed_on_retry(tool_specs) -> None:
    attempts = []

    @tool
    async def probe(value: str) -> str:
        """Test query."""
        attempts.append(value)
        if len(attempts) == 1:
            raise ConnectionError()
        return "成功"

    tool_specs["probe"] = tool_spec(probe)

    result = await execute_one(call(), specs=tool_specs)

    assert result.ok is True
    assert result.retry_count == 1
    assert result.tool_message.content == "成功"
    assert attempts == ["x", "x"]


@pytest.mark.anyio
async def test_timeout_cancels_each_attempt(tool_specs) -> None:
    cancelled = []

    @tool
    async def probe(value: str) -> str:
        """Test query."""
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append(True)
        return value

    tool_specs["probe"] = tool_spec(probe, timeout=0.01)

    result = await execute_one(call(), specs=tool_specs)

    assert json.loads(result.tool_message.content)["error"]["code"] == "timeout"
    assert result.retry_count == 1
    assert len(cancelled) == 2


@pytest.mark.anyio
async def test_invalid_arguments_do_not_execute_or_retry(tool_specs) -> None:
    attempts = []

    @tool
    async def probe(value: str) -> str:
        """Test query."""
        attempts.append(value)
        return value

    tool_specs["probe"] = tool_spec(probe)

    result = await execute_one(call(args={"wrong": "x"}), specs=tool_specs)

    assert json.loads(result.tool_message.content)["error"]["code"] == "invalid_arguments"
    assert result.retry_count == 0
    assert attempts == []


@pytest.mark.anyio
async def test_cancellation_propagates(tool_specs) -> None:
    @tool
    async def probe(value: str) -> str:
        """Test query."""
        raise asyncio.CancelledError()

    tool_specs["probe"] = tool_spec(probe)

    with pytest.raises(asyncio.CancelledError):
        await execute_one(call(), specs=tool_specs)


@pytest.mark.anyio
async def test_read_tools_run_concurrently_and_keep_result_order(monkeypatch, tool_specs) -> None:
    tool_calls = [
        call("query_order", {"order_id": "1001"}) | {"id": "a"},
        call("query_product", {"product_name": "猫爬架"}) | {"id": "b"},
        call("query_logistics", {"tracking_no": "SF635299210266"}) | {"id": "c"},
    ]
    started: list[str] = []
    all_started = asyncio.Event()

    async def fake_execute(tool_call, **kwargs) -> ToolRun:
        started.append(tool_call["id"])
        if len(started) == len(tool_calls):
            all_started.set()
        await all_started.wait()
        await asyncio.sleep({"a": 0.03, "b": 0.02, "c": 0}[tool_call["id"]])
        message = ToolMessage(
            content=f"result-{tool_call['id']}",
            name=tool_call["name"],
            tool_call_id=tool_call["id"],
        )
        return ToolRun(
            tool_call_id=tool_call["id"],
            name=tool_call["name"],
            ok=True,
            tool_message=message,
            status="success",
        )

    monkeypatch.setattr("app.tools.engine._execute_tool_call", fake_execute)

    runs = await asyncio.wait_for(
        execute_tool_calls(tool_calls, specs=tool_specs),
        timeout=0.5,
    )

    assert started == ["a", "b", "c"]
    assert [run.tool_call_id for run in runs] == ["a", "b", "c"]


@pytest.mark.anyio
async def test_write_tool_separates_read_batches(monkeypatch, tool_specs) -> None:
    tool_calls = [
        call("read_a") | {"id": "a"},
        call("read_b") | {"id": "b"},
        call("create_ticket", {"ticket_type": "咨询", "description": "问题"}) | {"id": "w"},
        call("read_c") | {"id": "c"},
    ]
    permissions = {
        "read_a": "read",
        "read_b": "read",
        "create_ticket": "write",
        "read_c": "read",
    }
    timeline: list[str] = []
    first_batch_started = asyncio.Event()

    async def fake_execute(tool_call, **kwargs) -> ToolRun:
        call_id = tool_call["id"]
        timeline.append(f"start:{call_id}")
        if call_id == "b":
            first_batch_started.set()
        if call_id in {"a", "b"}:
            await first_batch_started.wait()
        timeline.append(f"end:{call_id}")
        message = ToolMessage(
            content=f"result-{call_id}",
            name=tool_call["name"],
            tool_call_id=call_id,
        )
        return ToolRun(call_id, tool_call["name"], True, message, "success")

    tool_specs.update({name: SimpleNamespace(permission=value, source="builtin", mcp_server=None)
                       for name, value in permissions.items() if value == "read"})
    monkeypatch.setattr("app.tools.engine._execute_tool_call", fake_execute)
    monkeypatch.setattr("app.tools.engine.interrupt", lambda _: {"confirmed": True})

    runs = await execute_tool_calls(tool_calls, specs=tool_specs, conversation_id=1, ticket_requested=True)

    assert timeline.index("start:w") > timeline.index("end:a")
    assert timeline.index("start:w") > timeline.index("end:b")
    assert timeline.index("start:c") > timeline.index("end:w")
    assert [run.tool_call_id for run in runs] == ["a", "b", "w", "c"]
