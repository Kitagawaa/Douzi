import asyncio
import json
import sys
from urllib.parse import urlparse
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool

from app.tools import engine, registry


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_call(name="remote_probe", args=None):
    return {"name": name, "args": {"value": "测试"} if args is None else args,
            "id": "mcp-call-1", "type": "tool_call"}


def remote_spec(coroutine, **overrides):
    schema = {"type": "object", "properties": {"value": {"type": "string", "minLength": 1}},
              "required": ["value"], "additionalProperties": False}
    tool = StructuredTool.from_function(
        coroutine=coroutine, name="remote_probe", description="外部查询",
        args_schema=schema, response_format="content_and_artifact",
    )
    values = dict(name=tool.name, description=tool.description, json_schema=schema,
                  tool=tool, label="外部查询")
    values.update(overrides)
    return registry.ToolSpec(**values)


@pytest.mark.anyio
async def test_explicit_tool_snapshot_preserves_content_artifact_and_call_id():
    async def probe(value):
        return [{"type": "text", "text": json.dumps({"value": value}, ensure_ascii=False)}], {"structured_content": {"value": value}}

    spec = remote_spec(probe)
    runs = await engine.execute_tool_calls([make_call()], specs={spec.name: spec})

    assert runs[0].ok
    assert json.loads(runs[0].tool_message.content) == {"value": "测试"}
    assert runs[0].tool_message.artifact == {"structured_content": {"value": "测试"}}
    assert runs[0].tool_message.tool_call_id == "mcp-call-1"


@pytest.mark.anyio
@pytest.mark.parametrize("args", [{}, {"value": 123}, {"value": ""}, {"value": "a", "extra": True}])
async def test_dictionary_schema_rejects_bad_arguments_before_execution(args):
    executed = []

    async def probe(**kwargs):
        executed.append(kwargs)
        return "unexpected", None

    spec = remote_spec(probe)
    run, = await engine.execute_tool_calls([make_call(args=args)], specs={spec.name: spec})

    assert not executed
    assert not run.ok
    assert json.loads(run.tool_message.content)["error"]["code"] == "invalid_arguments"
    assert run.retry_count == 0


@pytest.mark.anyio
async def test_tool_error_message_is_failure_without_retry():
    executed = []

    async def probe(value):
        executed.append(value)
        return ToolMessage(content="没有查到这条记录", tool_call_id="mcp-call-1", status="error"), None

    spec = remote_spec(probe)
    run, = await engine.execute_tool_calls([make_call()], specs={spec.name: spec})

    assert not run.ok and run.tool_message.status == "error"
    assert executed == ["测试"]
    assert run.retry_count == 0


@pytest.mark.anyio
async def test_http_transport_failure_is_retried_but_write_is_not():
    executed = []

    async def probe(value):
        executed.append(value)
        raise httpx.ConnectError("upstream unavailable")

    spec = remote_spec(probe)
    run, = await engine.execute_tool_calls([make_call()], specs={spec.name: spec})
    assert not run.ok and run.retry_count == 1
    assert len(executed) == 2

    executed.clear()
    write = replace(spec, permission="write", max_retries=2)
    run, = await engine.execute_tool_calls([make_call()], specs={write.name: write})
    assert not run.ok and run.retry_count == 0
    assert run.error_code == "tool_not_allowed"
    assert len(executed) == 0


@pytest.mark.anyio
async def test_mixed_exception_group_is_not_retried():
    attempts = []

    async def probe(value):
        attempts.append(value)
        raise ExceptionGroup("mixed", [httpx.ConnectError("offline"), ValueError("bad data")])

    spec = remote_spec(probe)
    run, = await engine.execute_tool_calls([make_call()], specs={spec.name: spec})
    assert not run.ok and run.retry_count == 0
    assert len(attempts) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("status,retries", [(502, 1), (503, 1), (400, 0), (401, 0)])
async def test_http_status_errors_only_retry_temporary_failures(status, retries):
    async def probe(value):
        response = httpx.Response(status, request=httpx.Request("POST", "http://mcp.test/mcp"))
        response.raise_for_status()

    spec = remote_spec(probe)
    run, = await engine.execute_tool_calls([make_call()], specs={spec.name: spec})
    assert not run.ok and run.retry_count == retries


@pytest.mark.anyio
async def test_discovery_merges_tools_without_changing_builtin_registry(monkeypatch):
    assert hasattr(registry, "get_all_specs"), "需要按轮获取统一工具清单"
    from app.tools import mcp_client

    async def probe(value):
        return {"value": value}, None

    tool = remote_spec(probe).tool
    before = dict(registry._registry)
    monkeypatch.setattr(mcp_client, "fetch_mcp_tools", AsyncMock(return_value={"logistics": [tool]}))
    specs = await registry.get_all_specs()

    assert specs["remote_probe"].source == "mcp"
    assert specs["remote_probe"].mcp_server == "logistics"
    assert specs["remote_probe"].json_schema["required"] == ["value"]
    assert registry._registry == before
    assert "query_logistics" not in registry._registry

    monkeypatch.setattr(mcp_client, "fetch_mcp_tools", AsyncMock(return_value={"logistics": []}))
    assert "remote_probe" not in await registry.get_all_specs()
    assert "remote_probe" in specs


@pytest.mark.anyio
async def test_logistics_http_process_can_be_discovered_and_called(logistics_server_url, monkeypatch):
    from app.common.config import settings
    from app.tools import mcp_client

    monkeypatch.setattr(settings, "mcp_logistics_url", logistics_server_url)
    specs = await registry.get_all_specs()
    spec = specs["query_logistics"]
    assert spec.source == "mcp" and spec.mcp_server == "logistics"

    call = make_call("query_logistics", {"tracking_no": "SF635299210266"})
    first, = await engine.execute_tool_calls([call], specs=specs)
    second, = await engine.execute_tool_calls([call], specs=specs)
    result = json.loads(first.tool_message.content)
    assert first.ok and second.ok
    assert result == json.loads(second.tool_message.content)
    assert result["tracking_no"] == "SF635299210266"
    assert result["current_location"] == "上海转运中心"
    assert len(result["timeline"]) >= 2


@pytest.mark.anyio
async def test_discovery_failure_keeps_builtin_tools(monkeypatch):
    from app.common.config import settings
    from app.tools import mcp_client

    monkeypatch.setattr(settings, "mcp_logistics_url", "http://127.0.0.1:1/mcp")
    monkeypatch.setattr(settings, "mcp_discovery_timeout", 0.1)
    specs = await registry.get_all_specs()

    assert "query_logistics" not in specs
    run, = await engine.execute_tool_calls([make_call("query_order", {"order_id": "1001"})], specs=specs)
    assert run.ok


@pytest.mark.anyio
async def test_server_disconnect_after_discovery_is_retried(mcp_process, monkeypatch):
    from app.common.config import settings

    with mcp_process() as (url, process):
        monkeypatch.setattr(settings, "mcp_logistics_url", url)
        specs = await registry.get_all_specs()
        process.terminate()
        process.wait(timeout=10)
        run, = await engine.execute_tool_calls([
            make_call("query_logistics", {"tracking_no": "SF123"}),
        ], specs=specs)

    assert not run.ok and run.retry_count == 1


@pytest.mark.anyio
async def test_next_discovery_sees_new_tool_after_server_restart(mcp_process, tmp_path, monkeypatch):
    from app.common.config import settings

    server = tmp_path / "server.py"
    initial = 'from mcp_servers.logistics_server import mcp\n'
    run = 'mcp.run(transport="streamable-http")\n'
    server.write_text(initial + run)
    with mcp_process([sys.executable, str(server)]) as (url, _):
        monkeypatch.setattr(settings, "mcp_logistics_url", url)
        before = await registry.get_all_specs()
        assert "query_delivery_eta" not in before
        port = urlparse(url).port

    server.write_text(initial + '''
@mcp.tool()
async def query_delivery_eta(tracking_no: str) -> dict:
    """查询预计到达时间。"""
    return {"tracking_no": tracking_no, "eta": "明天"}
''' + run)
    with mcp_process([sys.executable, str(server)], port=port):
        after = await registry.get_all_specs()
        assert after["query_delivery_eta"].permission == "read"
        result, = await engine.execute_tool_calls([
            make_call("query_delivery_eta", {"tracking_no": "SF123"}),
        ], specs=after)

    assert "query_delivery_eta" not in before
    assert result.ok
    assert json.loads(result.tool_message.content) == {"tracking_no": "SF123", "eta": "明天"}
