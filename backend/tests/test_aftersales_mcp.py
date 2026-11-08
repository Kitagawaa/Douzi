import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.common.config import settings
from app.graph.build import build_graph
from app.graph.runtime import stream_graph
from app.graph.state import initial_turn_state
from app.tools import registry
from app.tools.mcp_client import fetch_mcp_tools
from app.tools.engine import execute_tool_calls


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server_urls(logistics_server_url, aftersales_server_url, monkeypatch):
    monkeypatch.setattr(settings, "mcp_logistics_url", logistics_server_url)
    monkeypatch.setattr(settings, "mcp_aftersales_url", aftersales_server_url)


def tool_call(name, args):
    return {"name": name, "args": args, "id": "aftersales-1", "type": "tool_call"}


@pytest.mark.anyio
async def test_two_independent_servers_supply_tools(server_urls):
    specs = await registry.get_all_specs()
    assert specs["query_logistics"].mcp_server == "logistics"
    for name, label in [("query_warranty", "查询在保状态"), ("query_return_status", "查询退货进度")]:
        assert specs[name].mcp_server == "aftersales"
        assert specs[name].label == label
        call = tool_call(name, {"order_id": "1001"})
        first, = await execute_tool_calls([call], specs=specs)
        second, = await execute_tool_calls([call], specs=specs)
        assert first.ok and second.ok
        assert first.tool_message.content == second.tool_message.content
        assert json.loads(first.tool_message.content)["order_id"] == "1001"


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["query_warranty", "query_return_status"])
async def test_missing_aftersales_record_is_not_a_service_failure(server_urls, name):
    specs = await registry.get_all_specs()
    run, = await execute_tool_calls([tool_call(name, {"order_id": "9999"})], specs=specs)
    payload = json.loads(run.tool_message.content)
    assert run.ok and run.retry_count == 0
    assert payload["found"] is False and "未找到" in payload["message"]
    assert "error" not in payload


@pytest.mark.anyio
@pytest.mark.parametrize("failed,missing,remaining", [
    ("logistics", "query_logistics", "query_warranty"),
    ("aftersales", "query_warranty", "query_logistics"),
])
async def test_one_server_failure_preserves_the_other(server_urls, monkeypatch, failed, missing, remaining):
    monkeypatch.setattr(settings, f"mcp_{failed}_url", "http://127.0.0.1:1/mcp")
    specs = await registry.get_all_specs()
    assert missing not in specs
    args = {"tracking_no": "SF123"} if remaining == "query_logistics" else {"order_id": "1001"}
    run, = await execute_tool_calls([tool_call(remaining, args)], specs=specs)
    assert run.ok


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["query_warranty", "query_return_status"])
@pytest.mark.parametrize("args", [{}, {"order_id": 1001}, {"order_id": ""}])
async def test_aftersales_requires_a_nonempty_string_order_id(server_urls, name, args):
    specs = await registry.get_all_specs()
    run, = await execute_tool_calls([tool_call(name, args)], specs=specs)
    assert not run.ok
    assert json.loads(run.tool_message.content)["error"]["code"] == "invalid_arguments"
    assert run.retry_count == 0


@pytest.mark.anyio
@pytest.mark.parametrize("question,name,label,field", [
    ("订单1001还在保吗？", "query_warranty", "查询在保状态", "warranty_status"),
    ("订单1001的退货处理到哪了？", "query_return_status", "查询退货进度", "return_status"),
])
async def test_aftersales_query_uses_business_route_and_http_tool(
    server_urls, graph_model, graph_responses, monkeypatch, question, name, label, field,
):
    # 模型边界固定返回；工具发现和执行仍连接两个真实服务进程。
    from app.tools import mcp_client
    monkeypatch.setattr(mcp_client, "fetch_mcp_tools", fetch_mcp_tools)
    specs = await registry.get_all_specs()
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"tool_calls": [{"id": "aftersales-1", "type": "function", "function": {
            "name": name, "arguments": '{"order_id":"1001"}',
        }}]},
        {"content": "这是模拟售后查询结果。"},
    ]
    graph = build_graph(graph_model, checkpointer=InMemorySaver(), specs=specs)
    config = {"configurable": {"thread_id": name}}
    state = initial_turn_state(user_id="u", conversation_id=None, message=question)
    events = [e async for e in stream_graph(state, graph=graph, config=config, specs=specs)]
    result, = [e["message"] for e in events if e["event"] == "tool_result"]
    assert json.loads(result.content)[field]
    assert {"event": "tool", "name": name, "label": label} in events
    snapshot = await graph.aget_state(config)
    assert snapshot.values["route"] == "business"
    assert "fetch_order" not in [e["node"] for e in snapshot.values["trace"]]
    assert events[-1]["event"] == "done"
