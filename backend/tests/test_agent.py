from collections.abc import AsyncIterator

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)

from app.core.agent import stream_agent_reply


class FakeBoundModel:
    def __init__(self, response: AIMessage) -> None:
        self.response = response

    async def ainvoke(self, messages: list) -> AIMessage:
        return self.response


class FakeModel:
    def __init__(self, first_response: AIMessage) -> None:
        self.first_response = first_response
        self.final_messages: list = []
        self.bind_calls = 0

    def bind_tools(self, tools: list, **kwargs: object) -> FakeBoundModel:
        self.bind_calls += 1
        self.bound_names = [tool.name for tool in tools]
        return FakeBoundModel(self.first_response)

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        self.final_messages = messages
        yield AIMessageChunk(content="订单 1001 正在运输中，")
        yield AIMessageChunk(content="目前位于上海转运中心。")


async def collect_events(model: FakeModel) -> list[dict[str, str]]:
    messages = [HumanMessage("订单 1001 的物流到哪了？")]
    return [event async for event in stream_agent_reply(model, messages)]


@pytest.mark.anyio
async def test_agent_returns_direct_answer_without_tool_event() -> None:
    model = FakeModel(AIMessage(content="您好，请问有什么可以帮助您？"))

    events = await collect_events(model)

    assert events == [
        {"event": "delta", "text": "您好，请问有什么可以帮助您？"},
        {"event": "done"},
    ]


@pytest.mark.anyio
async def test_agent_executes_logistics_tool_and_returns_streamed_answer() -> None:
    model = FakeModel(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "query_logistics",
                    "args": {"order_id": "1001"},
                    "id": "call_test_1",
                    "type": "tool_call",
                }
            ],
        )
    )

    events = await collect_events(model)

    assert [event["event"] for event in events] == [
        "assistant_tool_calls",
        "tool",
        "tool_result",
        "delta",
        "delta",
        "done",
    ]
    assert events[0]["message"].tool_calls[0]["name"] == "query_logistics"
    assert events[1] == {
        "event": "tool",
        "name": "query_logistics",
        "label": "查询物流",
    }
    assert isinstance(events[2]["message"], ToolMessage)
    assert events[2]["message"].tool_call_id == "call_test_1"
    assert isinstance(model.final_messages[0], HumanMessage)
    assert model.final_messages[0].content == "订单 1001 的物流到哪了？"
    assert isinstance(model.final_messages[1], AIMessage)
    assert model.final_messages[1].tool_calls[0]["name"] == "query_logistics"
    assert isinstance(model.final_messages[-1], ToolMessage)
    assert model.final_messages[-1].tool_call_id == "call_test_1"
    assert "上海转运中心" in model.final_messages[-1].content


@pytest.mark.anyio
async def test_agent_handles_all_calls_and_feeds_errors_back() -> None:
    model = FakeModel(AIMessage(content="", tool_calls=[
        {"name": "query_order", "args": {"order_id": "1001"}, "id": "a", "type": "tool_call"},
        {"name": "query_product", "args": {"product_name": "猫爬架"}, "id": "b", "type": "tool_call"},
        {"name": "missing", "args": {}, "id": "c", "type": "tool_call"},
    ]))
    events = await collect_events(model)
    assert set(model.bound_names) == {"query_order", "query_product", "query_logistics", "query_faq"}
    assert [e["label"] for e in events if e["event"] == "tool"] == ["查询订单", "查询商品", "未知工具"]
    assert len([e for e in events if e["event"] == "tool_result"]) == 3
    results = model.final_messages[2:]
    assert [m.tool_call_id for m in results] == ["a", "b", "c"]
    assert results[-1].status == "error"
    assert events[-1] == {"event": "done"}
