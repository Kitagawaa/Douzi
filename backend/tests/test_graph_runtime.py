import asyncio
from contextlib import aclosing
from unittest.mock import AsyncMock

import pytest

from app.db import low_confidence_repository
from app.graph.runtime import stream_graph
from app.graph.build import build_graph
from app.graph.state import initial_turn_state
from app.knowledge_base import retrieval


@pytest.fixture
def anyio_backend():
    return "asyncio"


def turn(message="帮我查订单"):
    return initial_turn_state(user_id="user-1", conversation_id=None, message=message)


@pytest.mark.anyio
async def test_runtime_releases_first_delta_before_reply_is_complete(graph_model, graph_responses):
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"content": "请提供订单号。", "chunks": ["请提供", "订单号。"], "control": {"started": started, "pause": release, "closed": closed}},
    ]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})) as events:
        first = await asyncio.wait_for(anext(events), 2)
        assert first == {"event": "delta", "text": "请提供"}
        assert not release.is_set()
        release.set()
        rest = [event async for event in events]
    assert "".join(e["text"] for e in [first, *rest] if e["event"] == "delta") == "请提供订单号。"
    assert rest[-1] == {"event": "done"}
    assert [e for e in rest if e["event"] == "answer"][0]["message"].content == "请提供订单号。"
    assert closed.is_set()
    final_request = graph_responses["requests"][-1]
    assert final_request["stream"] is True
    assert "tools" in final_request
    assert graph_responses["requests"][0]["stream"] is False


@pytest.mark.anyio
async def test_runtime_emits_citations_before_reply_and_hides_internal_model_output(monkeypatch, graph_model, graph_responses):
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "配送.md", "section_path": "运费"}
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit])))
    graph_responses["items"] = [{"content": '{"intent":"商品咨询"}'}, {"chunks": ["满99元", "包邮。[1]"]}]

    events = [e async for e in stream_graph(turn("运费怎么算？"), graph=build_graph(graph_model), config={"recursion_limit": 40})]

    assert [e["event"] for e in events] == ["citations", "delta", "delta", "answer", "done"]
    assert events[0]["items"][0]["chunk_id"] == 7
    assert "kind" not in str(events)


@pytest.mark.anyio
async def test_runtime_fixed_reply_does_not_call_agent(graph_model, graph_responses):
    graph_responses["items"] = [{"content": '{"intent":"闲聊"}'}]
    events = [e async for e in stream_graph(turn("你好"), graph=build_graph(graph_model), config={"recursion_limit": 40})]
    assert [e["event"] for e in events] == ["delta", "answer", "done"]
    assert events[0]["text"] == events[1]["message"].content
    assert len(graph_responses["requests"]) == 1


@pytest.mark.anyio
async def test_runtime_truncated_reply_does_not_publish_success(graph_model, graph_responses):
    graph_responses["items"] = [{"content": '{"intent":"订单"}'}, {"chunks": ["半段"], "finish_reason": "length"}]
    seen = []
    with pytest.raises(ValueError):
        async for event in stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40}):
            seen.append(event)
    assert [e["event"] for e in seen] == ["delta"]


@pytest.mark.anyio
async def test_closing_runtime_cancels_underlying_model_stream(graph_model, graph_responses):
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"chunks": ["首段", "后续"], "control": {"started": started, "pause": release, "closed": closed}},
    ]
    events = stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})
    assert (await asyncio.wait_for(anext(events), 2))["event"] == "delta"
    await asyncio.wait_for(events.aclose(), 2)
    await asyncio.wait_for(closed.wait(), 2)
    assert not release.is_set()


@pytest.mark.anyio
async def test_streamed_reply_uses_latest_cumulative_usage_instead_of_adding_each_chunk(graph_model, graph_responses):
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"chunks": ["请提供", "订单号。"], "repeat_usage": True},
    ]
    updates = []
    async for part in build_graph(graph_model).astream(turn(), stream_mode=["messages", "updates"], version="v2"):
        if part["type"] == "updates":
            updates.append(part["data"])
    reply = next(u["agent_llm"] for u in updates if "agent_llm" in u)
    assert reply["tokens_used"] == 15  # 一次调用的累计用量，不重复相加。
    assert reply["messages"][0].usage_metadata["total_tokens"] == 15
    assert graph_responses["requests"][1]["stream"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("finish_reason", [None, "content_filter"])
async def test_incomplete_or_filtered_model_stream_never_becomes_success(graph_model, graph_responses, finish_reason):
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"chunks": ["只有半段"], "finish_reason": finish_reason, "control": {"eof": finish_reason is None}},
    ]
    seen = []
    with pytest.raises(ValueError):
        async for event in stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40}):
            seen.append(event)
    assert [e["event"] for e in seen] == ["delta"]


@pytest.mark.anyio
async def test_tool_prelude_streams_before_completion_without_exposing_tool_fields(monkeypatch, graph_model, graph_responses):
    from app.tools.builtin.orders import query_order

    monkeypatch.setattr(query_order, "coroutine", AsyncMock(return_value={"status": "PRIVATE_RESULT"}))
    release, closed = asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"content": "我来查询一下。", "same_chunk": True, "tool_calls": [{
            "id": "PRIVATE_CALL_ID", "type": "function",
            "function": {"name": "query_order", "arguments": '{"order_id":"PRIVATE_ARGUMENT"}'},
        }], "control": {"pause": release, "closed": closed}},
        {"chunks": ["已经查到，", "订单已发货。"]},
    ]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})) as events:
        first = await asyncio.wait_for(anext(events), 2)
        assert first == {"event": "delta", "text": "我来查询一下。"}
        assert not release.is_set()
        release.set()
        rest = [event async for event in events]
    public = [e for e in [first, *rest] if e["event"] in ("delta", "tool", "citations", "done")]
    assert "".join(e["text"] for e in public if e["event"] == "delta") == "我来查询一下。已经查到，订单已发货。"
    assert "PRIVATE_" not in str(public)
    assert rest[-1] == {"event": "done"}
    assert any("PRIVATE_RESULT" in e["message"].text for e in rest if e["event"] == "tool_result")
    assert closed.is_set()
    assert len(graph_responses["requests"]) == 3


@pytest.mark.anyio
async def test_runtime_keeps_numbering_when_agent_retrieves_more_knowledge(monkeypatch, graph_model, graph_responses):
    from test_graph_build import classified, tool_request

    first = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "配送.md"}
    second = {**first, "id": 9, "questions": "退货运费", "answer": "依退货原因确定"}
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(side_effect=[
        retrieval.RetrievalResult([first], "matched", .9, .3, [first]),
        retrieval.RetrievalResult([second], "matched", .9, .3, [second]),
    ]))
    graph_responses["items"] = [
        classified("商品咨询"),
        {**tool_request("query_faq", {"keyword": "退货运费"}, "faq"), "content": "配送政策见[1]，再查退货。"},
        {"content": "退货运费依据见[2]。"},
    ]
    events = [e async for e in stream_graph(turn("运费和退货运费？"), graph=build_graph(graph_model), config={"recursion_limit": 40})]
    visible = [e for e in events if e["event"] in ("citations", "delta")]
    assert [e["event"] for e in visible] == ["citations", "delta", "citations", "delta"]
    assert [c["n"] for c in visible[0]["items"]] == [1]
    assert [(c["n"], c["chunk_id"]) for c in visible[2]["items"]] == [(1, 7), (2, 9)]


@pytest.fixture
def agent_log_records(caplog):
    import logging
    logger = logging.getLogger("agent")
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)
    logger.setLevel(previous_level)
    logger.propagate = previous_propagate


def graph_summaries(records):
    import json
    return [json.loads(record.getMessage().removeprefix("graph_run "))
            for record in records.records if record.name == "agent"]


@pytest.mark.anyio
async def test_graph_summary_preserves_loop_counts_and_hides_content(monkeypatch, graph_model, graph_responses, agent_log_records):
    from test_graph_build import classified, tool_request
    from app.tools.builtin.orders import query_order
    monkeypatch.setattr(query_order, "coroutine", AsyncMock(return_value={"private": "PRIVATE_RESULT"}))
    graph_responses["items"] = [
        classified("订单"), tool_request("query_order", {"order_id": "PRIVATE_ARGUMENT"}, "PRIVATE_ID"),
        {"content": "PRIVATE_ANSWER"},
    ]
    state = turn("PRIVATE_QUESTION")
    state["conversation_id"] = 1001
    events = [e async for e in stream_graph(state, graph=build_graph(graph_model), config={"recursion_limit": 40})]
    assert events[-1]["event"] == "done"
    summary, = graph_summaries(agent_log_records)
    assert summary["conversation_id"] == 1001
    assert summary["status"] == "success"
    assert summary["intent"] == "订单" and summary["route"] == "business"
    assert summary["nodes"] == ["coref", "classify_intent", "agent_llm", "agent_tools", "agent_llm"]
    assert summary["tools"] == [{"name": "query_order", "status": "success"}]
    assert summary["agent_steps"] == 2 and summary["tokens_used"] == 30
    assert summary["token_usage_estimated"] is False
    assert summary["stop_reason"] is None and summary["error_type"] is None
    assert summary["elapsed_ms"] >= 0
    assert "PRIVATE_" not in str(summary)


@pytest.mark.anyio
async def test_graph_error_summary_keeps_progress_and_error_type(graph_model, graph_responses, agent_log_records):
    graph_responses["items"] = [{"content": '{"intent":"订单"}'}, {"chunks": ["PRIVATE_PARTIAL"], "control": {"error": RuntimeError("PRIVATE_ERROR")}}]
    with pytest.raises(RuntimeError):
        _ = [e async for e in stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})]
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == "error"
    assert summary["error_type"] == "RuntimeError"
    assert summary["nodes"] == ["coref", "classify_intent"]
    assert "PRIVATE_" not in str(summary)


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_task", [False, True])
async def test_graph_close_writes_one_cancelled_summary(graph_model, graph_responses, agent_log_records, cancel_task):
    closed, release, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"chunks": ["首段", "后续"], "control": {"pause": release, "closed": closed, "started": started}},
    ]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})) as events:
        await asyncio.wait_for(anext(events), 2)
        if cancel_task:
            pending = asyncio.create_task(anext(events))
            await asyncio.wait_for(started.wait(), 2)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    await asyncio.wait_for(closed.wait(), 2)
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == "cancelled"
    assert summary["nodes"] == ["coref", "classify_intent"]
    assert not release.is_set()


@pytest.mark.anyio
async def test_graph_success_is_logged_before_answer_and_not_changed_on_close(graph_model, graph_responses, agent_log_records):
    graph_responses["items"] = [{"content": '{"intent":"闲聊"}'}]
    async with aclosing(stream_graph(turn("你好"), graph=build_graph(graph_model), config={"recursion_limit": 40})) as events:
        assert (await anext(events))["event"] == "delta"
        assert graph_summaries(agent_log_records) == []
        assert (await anext(events))["event"] == "answer"
        assert graph_summaries(agent_log_records)[0]["status"] == "success"
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == "success" and summary["agent_steps"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize("truncated", [False, True])
async def test_graph_logs_stop_reason_and_reported_usage(monkeypatch, graph_model, graph_responses, agent_log_records, truncated):
    from app.graph.nodes import agent_llm
    from test_graph_build import tool_request
    monkeypatch.setattr(agent_llm, "MAX_AGENT_STEPS", 1)
    graph_responses["items"] = [
        {"content": '{"intent":"订单"}'},
        {"content": "PRIVATE_PARTIAL", "finish_reason": "length"} if truncated
        else tool_request("query_order", {"order_id": "1001"}, "pending"),
    ]
    if truncated:
        with pytest.raises(ValueError):
            _ = [e async for e in stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})]
    else:
        _ = [e async for e in stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})]
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == ("error" if truncated else "success")
    assert summary["stop_reason"] == ("output_limit" if truncated else "step_limit")
    assert summary["agent_steps"] == 1 and summary["tokens_used"] == 15


@pytest.mark.anyio
@pytest.mark.parametrize("close_on", ["citations", "tool_result"])
async def test_cancel_keeps_all_tools_from_completed_node(monkeypatch, graph_model, graph_responses, agent_log_records, close_on):
    from test_graph_build import classified, tool_request
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "规则.md"}
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(
        return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit]),
    ))
    calls = [
        *tool_request("query_faq", {"keyword": "运费"}, "faq")["tool_calls"],
        *tool_request("query_order", {"order_id": "1001"}, "order")["tool_calls"],
    ]
    graph_responses["items"] = [classified("订单"), {"tool_calls": calls}, {"content": "最终回复"}]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model), config={"recursion_limit": 40})) as events:
        async for event in events:
            if event["event"] == close_on:
                break
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == "cancelled"
    assert summary["nodes"][-1] == "agent_tools"
    assert summary["tools"] == [
        {"name": "query_faq", "status": "success"},
        {"name": "query_order", "status": "success"},
    ]
