import asyncio
import json
from contextlib import aclosing
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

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
async def test_runtime_releases_first_delta_before_reply_is_complete(graph_model, graph_responses, tool_specs):
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "请提供订单号。", "chunks": ["请提供", "订单号。"], "control": {"started": started, "pause": release, "closed": closed}},
    ]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)) as events:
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
async def test_runtime_emits_citations_before_reply_and_hides_internal_model_output(monkeypatch, graph_model, graph_responses, tool_specs):
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "配送.md", "section_path": "运费"}
    search = AsyncMock(return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit]))
    monkeypatch.setattr(retrieval, "search_knowledge_result", search)
    graph_responses["items"] = [
        {"content": '{"intent":"商品咨询","confidence":0.95}'},
        {"content": '{"terms":["邮费"]}'}, {"content": '{"useful":true,"reason":"证据明确"}'},
        {"chunks": ["满99元", "包邮。[1]"]},
    ]

    events = [e async for e in stream_graph(turn("运费怎么算？"), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]

    assert [e["event"] for e in events] == ["citations", "delta", "delta", "answer", "done"]
    assert events[0]["items"][0]["chunk_id"] == 7
    assert "kind" not in str(events)
    assert "".join(e["text"] for e in events if e["event"] == "delta") == "满99元包邮。[1]"
    search.assert_awaited_once_with("运费怎么算？", 10, bm25_text="运费怎么算？ 邮费", threshold=.15)
    assert graph_responses["requests"][1]["stream"] is False
    check = graph_responses["requests"][2]
    assert check["stream"] is False
    assert "运费怎么算？" in check["messages"][-1]["content"]
    assert "满99元包邮" in check["messages"][-1]["content"]


@pytest.mark.anyio
@pytest.mark.parametrize("decision,reason,timeout", [
    ('{"useful":false,"reason":"缺少银卡生日礼规则"}', "缺少银卡生日礼规则", False),
    ('{"reason":"缺少必填字段"}', "证据自评失败", False),
    ('{"useful":true,"reason":"   "}', "证据自评失败", False),
    ('{"useful":true,"reason":"证据明确","extra":1}', "证据自评失败", False),
    ('{"useful":true,"reason":"证据明确"}', "证据自评失败", True),
])
async def test_self_check_falls_back_and_records_snapshot(
    monkeypatch, graph_model, graph_responses, tool_specs, decision, reason, timeout,
):
    hit = {"id": 7, "questions": "会员生日礼", "answer": "金卡有生日礼", "score": .9}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=
        retrieval.RetrievalResult([hit], "matched", .9, .15, [hit])))
    write = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", write)
    graph_responses["items"] = [
        {"content": '{"intent":"商品咨询","confidence":0.95}'},
        {"content": decision},
        {"content": "如果错误放行，就会输出这条回复。"},
    ]
    if timeout:
        monkeypatch.setattr("app.graph.nodes.confidence_check.SELF_CHECK_TIMEOUT_SECONDS", 0, raising=False)
    question = "银卡和金卡分别有什么生日礼？"

    events = [event async for event in stream_graph(
        turn(question), graph=build_graph(graph_model, specs=tool_specs), config={}, specs=tool_specs,
    )]

    assert [event["event"] for event in events] == ["delta", "answer", "actions", "done"]
    assert events[0]["text"] == "暂时没有查到足够明确的知识依据，无法准确回答这个问题。"
    write.assert_awaited_once_with(
        conversation_id=None, raw_question=question, source="self_check", reason=reason,
        top_score=.9, threshold=.15, retrieved_chunks=[{
            "chunk_id": 7, "source_file": None, "section_path": "",
            "question": "会员生日礼", "answer": "金卡有生日礼", "score": .9,
        }],
    )


@pytest.mark.anyio
async def test_runtime_fixed_reply_does_not_call_agent(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [{"content": '{"intent":"闲聊","confidence":0.95}'}]
    events = [e async for e in stream_graph(turn("你好"), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]
    assert [e["event"] for e in events] == ["delta", "answer", "done"]
    assert events[0]["text"] == events[1]["message"].content
    assert len(graph_responses["requests"]) == 1


@pytest.mark.anyio
async def test_runtime_truncated_reply_does_not_publish_success(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [{"content": '{"intent":"订单","confidence":0.95}'}, {"chunks": ["半段"], "finish_reason": "length"}]
    seen = []
    with pytest.raises(ValueError):
        async for event in stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs):
            seen.append(event)
    assert [e["event"] for e in seen] == ["delta"]


@pytest.mark.anyio
async def test_closing_runtime_cancels_underlying_model_stream(graph_model, graph_responses, tool_specs):
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"chunks": ["首段", "后续"], "control": {"started": started, "pause": release, "closed": closed}},
    ]
    events = stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)
    assert (await asyncio.wait_for(anext(events), 2))["event"] == "delta"
    await asyncio.wait_for(events.aclose(), 2)
    await asyncio.wait_for(closed.wait(), 2)
    assert not release.is_set()


@pytest.mark.anyio
async def test_streamed_reply_uses_latest_cumulative_usage_instead_of_adding_each_chunk(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"chunks": ["请提供", "订单号。"], "repeat_usage": True},
    ]
    updates = []
    async for part in build_graph(graph_model, specs=tool_specs).astream(turn(), stream_mode=["messages", "updates"], version="v2"):
        if part["type"] == "updates":
            updates.append(part["data"])
    reply = next(u["agent_llm"] for u in updates if "agent_llm" in u)
    assert reply["tokens_used"] == 15  # 一次调用的累计用量，不重复相加。
    assert reply["messages"][0].usage_metadata["total_tokens"] == 15
    assert graph_responses["requests"][1]["stream"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("finish_reason", [None, "content_filter"])
async def test_incomplete_or_filtered_model_stream_never_becomes_success(graph_model, graph_responses, finish_reason, tool_specs):
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"chunks": ["只有半段"], "finish_reason": finish_reason, "control": {"eof": finish_reason is None}},
    ]
    seen = []
    with pytest.raises(ValueError):
        async for event in stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs):
            seen.append(event)
    assert [e["event"] for e in seen] == ["delta"]


@pytest.mark.anyio
async def test_tool_prelude_streams_before_completion_without_exposing_tool_fields(monkeypatch, graph_model, graph_responses, tool_specs):
    from app.tools.builtin.orders import query_order

    monkeypatch.setattr(query_order, "coroutine", AsyncMock(return_value={"status": "PRIVATE_RESULT"}))
    release, closed = asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "我来查询一下。", "same_chunk": True, "tool_calls": [{
            "id": "PRIVATE_CALL_ID", "type": "function",
            "function": {"name": "query_order", "arguments": '{"order_id":"PRIVATE_ARGUMENT"}'},
        }], "control": {"pause": release, "closed": closed}},
        {"chunks": ["已经查到，", "订单已发货。"]},
    ]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)) as events:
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
async def test_runtime_keeps_numbering_when_agent_retrieves_more_knowledge(monkeypatch, graph_model, graph_responses, tool_specs):
    from test_graph_build import classified, tool_request

    first = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "配送.md"}
    second = {**first, "id": 9, "questions": "退货运费", "answer": "依退货原因确定"}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(side_effect=[
        retrieval.RetrievalResult([first], "matched", .9, .3, [first]),
        retrieval.RetrievalResult([second], "matched", .9, .3, [second]),
    ]))
    graph_responses["items"] = [
        classified("商品咨询"),
        {"content": '{"useful":true,"reason":"证据明确"}'},
        {**tool_request("query_faq", {"keyword": "退货运费"}, "faq"), "content": "配送政策见[1]，再查退货。"},
        {"content": "退货运费依据见[2]。"},
    ]
    events = [e async for e in stream_graph(turn("运费和退货运费？"), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]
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
    return [json.loads(record.getMessage().removeprefix("graph_run "))
            for record in records.records if record.name == "agent" and record.getMessage().startswith("graph_run ")]


def graph_nodes(records):
    return [json.loads(record.getMessage().removeprefix("graph_node "))
            for record in records.records if record.getMessage().startswith("graph_node ")]


@pytest.mark.anyio
async def test_completed_nodes_are_logged_before_turn_finishes(graph_model, graph_responses, agent_log_records, tool_specs):
    graph_responses["items"] = [{"content": '{"intent":"闲聊","confidence":0.95}'}]
    state = turn("PRIVATE_QUESTION")
    state["conversation_id"] = 1001
    async with aclosing(stream_graph(state, graph=build_graph(graph_model, specs=tool_specs), config={}, specs=tool_specs)) as events:
        assert (await anext(events))["event"] == "delta"
        nodes = [item for item in graph_nodes(agent_log_records) if "outcome" in item]
        assert [item["node"] for item in nodes] == ["coref", "classify_intent", "chitchat_reply"]
        assert all(item["conversation_id"] == 1001 for item in nodes)
        assert nodes[0]["outcome"] == "passthrough"
        assert nodes[1]["outcome"] == "闲聊"
        assert all(item["total_elapsed_ms"] >= 0 for item in nodes)
        assert "PRIVATE_" not in str(nodes)
        inputs = [item for item in graph_nodes(agent_log_records) if item.get("phase") == "model_input"]
        assert [item["node"] for item in inputs] == ["classify_intent"]
        assert graph_summaries(agent_log_records) == []
        assert (await anext(events))["event"] == "answer"
        assert len(graph_summaries(agent_log_records)) == 1


@pytest.mark.anyio
async def test_graph_summary_preserves_loop_counts_and_hides_content(monkeypatch, graph_model, graph_responses, agent_log_records, tool_specs):
    from test_graph_build import classified, tool_request
    from app.tools.builtin.orders import query_order
    monkeypatch.setattr(query_order, "coroutine", AsyncMock(return_value={"private": "PRIVATE_RESULT"}))
    graph_responses["items"] = [
        {"content": "查询订单1001"},
        classified("订单"), tool_request("query_order", {"order_id": "PRIVATE_ARGUMENT"}, "PRIVATE_ID"),
        {"content": "PRIVATE_ANSWER"},
    ]
    state = turn("PRIVATE_QUESTION")
    state["conversation_id"] = 1001
    state["summary"] = "早期聊过订单1001。"
    state["summary_upto_msg_id"] = 2
    state["layer1_from_msg_id"] = 4
    state["messages"][:0] = [
        HumanMessage("已摘要的原文", id="db-1"), AIMessage("原始答复", id="db-2"),
        HumanMessage("之前的问题", id="db-3"), AIMessage("答" * 80, id="db-4"),
    ]
    events = [e async for e in stream_graph(state, graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]
    assert events[-1]["event"] == "done"
    summary, = graph_summaries(agent_log_records)
    assert summary["conversation_id"] == 1001
    assert summary["status"] == "success"
    assert summary["intent"] == "订单" and summary["route"] == "business"
    assert summary["intent_confidence"] == .95
    assert summary["nodes"] == ["coref", "classify_intent", "agent_llm", "agent_tools", "agent_llm"]
    assert summary["tools"] == [{"name": "query_order", "status": "success"}]
    assert summary["agent_steps"] == 2 and summary["tokens_used"] == 30
    assert summary["token_usage_estimated"] is False
    assert summary["stop_reason"] is None and summary["error_type"] is None
    assert summary["elapsed_ms"] >= 0
    assert "PRIVATE_" not in str(summary)
    node_logs = graph_nodes(agent_log_records)
    outcomes = [item for item in node_logs if "outcome" in item]
    assert [item["node"] for item in outcomes] == summary["nodes"]
    assert "PRIVATE_" not in str(outcomes)
    inputs = [item for item in node_logs if item.get("phase") == "model_input"]
    assert [item["node"] for item in inputs] == ["coref", "classify_intent", "agent_llm", "agent_llm"]
    assert [item.get("step") for item in inputs] == [None, None, 1, 2]
    assert [item["step"] for item in outcomes if item["node"] == "agent_llm"] == [1, 2]
    assert [item["model_input"]["question"] for item in inputs] == [
        "PRIVATE_QUESTION", "查询订单1001", "查询订单1001", "查询订单1001",
    ]
    for item, request in zip(inputs, graph_responses["requests"], strict=True):
        logged = item["model_input"]
        assert logged["summary"] == state["summary"]
        assert logged["history"] == [
            {"role": "user", "content": "之前的问题"},
            {"role": "assistant", "content": "答" * 60 + "…（略）"},
        ]
        sent = "\n".join(message["content"] or "" for message in request["messages"])
        assert all(message["content"] in sent for message in logged["history"])
        assert logged["summary"] in sent
        assert "已摘要的原文" not in sent
    assert "PRIVATE_RESULT" not in str(inputs)


@pytest.mark.anyio
async def test_graph_error_summary_keeps_progress_and_error_type(graph_model, graph_responses, agent_log_records, tool_specs):
    graph_responses["items"] = [{"content": '{"intent":"订单","confidence":0.95}'}, {"chunks": ["PRIVATE_PARTIAL"], "control": {"error": RuntimeError("PRIVATE_ERROR")}}]
    with pytest.raises(RuntimeError):
        _ = [e async for e in stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == "error"
    assert summary["error_type"] == "RuntimeError"
    assert summary["nodes"] == ["coref", "classify_intent"]
    assert "PRIVATE_" not in str(summary)
    assert any(item["node"] == "agent_llm" and item.get("phase") == "model_input"
               for item in graph_nodes(agent_log_records))


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_task", [False, True])
async def test_graph_close_writes_one_cancelled_summary(graph_model, graph_responses, agent_log_records, cancel_task, tool_specs):
    closed, release, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"chunks": ["首段", "后续"], "control": {"pause": release, "closed": closed, "started": started}},
    ]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)) as events:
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
async def test_graph_success_is_logged_before_answer_and_not_changed_on_close(graph_model, graph_responses, agent_log_records, tool_specs):
    graph_responses["items"] = [{"content": '{"intent":"闲聊","confidence":0.95}'}]
    async with aclosing(stream_graph(turn("你好"), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)) as events:
        assert (await anext(events))["event"] == "delta"
        assert graph_summaries(agent_log_records) == []
        assert (await anext(events))["event"] == "answer"
        assert graph_summaries(agent_log_records)[0]["status"] == "success"
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == "success" and summary["agent_steps"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize("truncated", [False, True])
async def test_graph_logs_stop_reason_and_reported_usage(monkeypatch, graph_model, graph_responses, agent_log_records, truncated, tool_specs):
    from app.graph.nodes import agent_llm
    from test_graph_build import tool_request
    monkeypatch.setattr(agent_llm.settings, "max_agent_steps", 1)
    graph_responses["items"] = [
        {"content": '{"intent":"订单","confidence":0.95}'},
        {"content": "PRIVATE_PARTIAL", "finish_reason": "length"} if truncated
        else tool_request("query_order", {"order_id": "1001"}, "pending"),
    ]
    if truncated:
        with pytest.raises(ValueError):
            _ = [e async for e in stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]
    else:
        _ = [e async for e in stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)]
    summary, = graph_summaries(agent_log_records)
    assert summary["status"] == ("error" if truncated else "success")
    assert summary["stop_reason"] == ("output_limit" if truncated else "step_limit")
    assert summary["agent_steps"] == 1 and summary["tokens_used"] == 15


@pytest.mark.anyio
@pytest.mark.parametrize("close_on", ["citations", "tool_result"])
async def test_cancel_keeps_all_tools_from_completed_node(monkeypatch, graph_model, graph_responses, agent_log_records, close_on, tool_specs):
    from test_graph_build import classified, tool_request
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "规则.md"}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(
        return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit]),
    ))
    calls = [
        *tool_request("query_faq", {"keyword": "运费"}, "faq")["tool_calls"],
        *tool_request("query_order", {"order_id": "1001"}, "order")["tool_calls"],
    ]
    graph_responses["items"] = [classified("订单"), {"tool_calls": calls}, {"content": "最终回复"}]
    async with aclosing(stream_graph(turn(), graph=build_graph(graph_model, specs=tool_specs), config={"recursion_limit": 40}, specs=tool_specs)) as events:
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


@pytest.mark.anyio
async def test_coref_output_reaches_classifier_without_leaking_into_sse(graph_model, graph_responses, tool_specs):
    from langchain_core.messages import HumanMessage, AIMessage

    state = initial_turn_state(user_id='user-1', conversation_id=None, message='它到哪了？',
                               history=[HumanMessage('订单1001'), AIMessage('已发货')])
    graph_responses['items'] = [
        {'content': '订单1001到哪了？'}, {'content': '{"intent":"物流","confidence":0.95}'},
        {'content': '请稍候，我来查询。'},
    ]
    events = [e async for e in stream_graph(state, graph=build_graph(graph_model, specs=tool_specs), config={}, specs=tool_specs)]
    assert ''.join(e['text'] for e in events if e['event'] == 'delta') == '请稍候，我来查询。'
    coref_request, classifier_request, _ = graph_responses['requests']
    assert coref_request['stream'] is False
    assert classifier_request['messages'][-1]['content'] == '订单1001到哪了？'
    assert events[-1]['event'] == 'done'
