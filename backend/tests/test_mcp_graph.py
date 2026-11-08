import json
import inspect

import pytest
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.runtime import stream_graph
from app.graph.state import initial_turn_state
from app.tools import registry
from app.tools.engine import execute_tool_calls
from app.graph.nodes.agent_llm import agent_llm
from app.graph.nodes.agent_tools import agent_tools


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize("entrypoint,args,kwargs", [
    (execute_tool_calls, ([],), {}),
    (build_graph, (None,), {}),
    (agent_llm, ({},), {"model": None}),
    (agent_tools, ({},), {}),
    (stream_graph, ({},), {"graph": None, "config": {}}),
])
def test_entrypoints_require_an_explicit_tool_snapshot(entrypoint, args, kwargs):
    with pytest.raises(TypeError, match="specs"):
        result = entrypoint(*args, **kwargs)
        if inspect.iscoroutine(result):
            result.close()


@pytest.mark.anyio
async def test_graph_uses_one_snapshot_for_binding_execution_and_labels(graph_model, graph_responses):
    @tool
    async def query_delivery_eta(tracking_no: str) -> dict:
        """查询预计到达时间。"""
        return {"tracking_no": tracking_no, "eta": "明天"}

    spec = registry.ToolSpec(
        name=query_delivery_eta.name, description=query_delivery_eta.description,
        json_schema=query_delivery_eta.tool_call_schema.model_json_schema(),
        tool=query_delivery_eta, label="查询到达时间", source="mcp", mcp_server="logistics",
    )
    specs = {**registry._registry, spec.name: spec}
    graph_responses["items"] = [
        {"content": '{"intent":"物流","confidence":0.95}'},
        {"tool_calls": [{"id": "eta-1", "type": "function", "function": {
            "name": spec.name, "arguments": '{"tracking_no":"SF123"}',
        }}]},
        {"content": "模拟物流预计明天到达。"},
    ]
    graph = build_graph(graph_model, checkpointer=InMemorySaver(), specs=specs)
    config = {"configurable": {"thread_id": "snapshot-test"}}
    state = initial_turn_state(user_id="u", conversation_id=None, message="SF123什么时候到？")
    events = [event async for event in stream_graph(state, graph=graph, config=config, specs=specs)]

    assert {"event": "tool", "name": spec.name, "label": "查询到达时间"} in events
    result, = [event["message"] for event in events if event["event"] == "tool_result"]
    assert json.loads(result.content) == {"tracking_no": "SF123", "eta": "明天"}
    assert result.tool_call_id == "eta-1"
    assert spec.name in {item["function"]["name"] for item in graph_responses["requests"][1]["tools"]}
    assert spec.name not in registry._registry
    snapshot = await graph.aget_state(config)
    assert "specs" not in snapshot.values
    assert events[-1]["event"] == "done"
