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
                    "args": {"tracking_no": "SF635299210266"},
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


@pytest.mark.anyio
async def test_faq_citations_match_model_evidence_and_precede_answer(monkeypatch):
    import json
    from unittest.mock import AsyncMock
    from app.knowledge_base import retrieval

    first = {"id": 7, "questions": "运费", "answer": "运费原文", "source_file": "配送.md", "section_path": "配送 / 运费"}
    second = {"id": 9, "questions": "退货", "answer": "退货原文", "source_file": "售后.md", "section_path": "售后 / 退货"}
    third = {"id": 12, "questions": "保修", "answer": "保修原文", "source_file": "售后.md", "section_path": "售后 / 保修"}
    async def search(question):
        hits = [first, second] if question == "运费和退货" else [second, third]
        return retrieval.RetrievalResult(hits, "matched", .9, .3, hits)
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(side_effect=search))
    model = FakeModel(AIMessage(content="", tool_calls=[
        {"name": "query_faq", "args": {"keyword": "运费和退货"}, "id": "faq-1", "type": "tool_call"},
        {"name": "query_faq", "args": {"keyword": "退货和保修"}, "id": "faq-2", "type": "tool_call"},
    ]))
    events = await collect_events(model)
    kinds = [e["event"] for e in events]
    assert kinds == ["assistant_tool_calls", "tool", "tool", "tool_result", "tool_result",
                     "citations", "delta", "delta", "done"]
    sources = next(e["items"] for e in events if e["event"] == "citations")
    assert [(c["chunk_id"], c["n"]) for c in sources] == [(7, 1), (9, 2), (12, 3)]
    tools = [e["message"] for e in events if e["event"] == "tool_result"]
    assert all(t.artifact is None for t in tools)
    assert [t.tool_call_id for t in tools] == ["faq-1", "faq-2"]
    assert model.final_messages[-2:] == tools
    assert json.loads(tools[0].content)["hits"] == sources[:2]
    assert json.loads(tools[1].content)["hits"] == sources[1:]


@pytest.mark.anyio
@pytest.mark.parametrize("failure", [False, True])
async def test_faq_without_evidence_has_no_citations(monkeypatch, failure):
    import json
    from unittest.mock import AsyncMock
    from app.knowledge_base import retrieval

    search = AsyncMock(side_effect=ConnectionError() if failure else None, return_value=retrieval.RetrievalResult([], "no_hit", None, .3, []))
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)
    model = FakeModel(AIMessage(content="", tool_calls=[
        {"name": "query_faq", "args": {"keyword": "未知问题"}, "id": "faq", "type": "tool_call"},
    ]))
    events = await collect_events(model)
    assert not any(e["event"] == "citations" for e in events)
    result = model.final_messages[-1]
    if failure:
        assert result.status == "error"
        assert result.artifact is None
        assert json.loads(result.content)["error"]["code"] == "connection_error"
    else:
        assert json.loads(result.content)["hits"] == []
        assert result.artifact['low_confidence']['top_score'] is None
        assert result.artifact['low_confidence']['retrieved_chunks'] == []
        tool_event = next(e for e in events if e['event'] == 'tool_result')
        assert tool_event['message'].artifact == result.artifact
