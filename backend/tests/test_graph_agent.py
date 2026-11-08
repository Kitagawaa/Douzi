import asyncio
import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai import APIConnectionError, APITimeoutError, AuthenticationError

from app.graph.nodes import agent_llm as agent_module
from app.graph.nodes.agent_llm import agent_llm
from app.graph.state import initial_turn_state
from app.knowledge_base.retrieval import RetrievalResult
from app.tools import registry


@pytest.fixture
def anyio_backend():
    return "asyncio"


def agent_state(question="查订单1001", intent="订单"):
    state = initial_turn_state(user_id="user-1", conversation_id=None, message=question)
    state["resolved_query"] = state["messages"][-1].content
    state["intent"] = intent
    return state


def tool_response(name="query_order", args=None, call_id="order-1"):
    return {"content": "", "tool_calls": [{
        "id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args if args is not None else {"order_id": "1001"}),
        },
    }]}


@pytest.mark.anyio
@pytest.mark.parametrize("answer", ["订单已发货（模拟查询结果）。", "请提供订单号。"])
async def test_agent_answers_in_one_call_with_real_usage(graph_model, graph_responses, answer, tool_specs):
    graph_responses["items"] = [{"content": answer}]
    state = agent_state()
    before = deepcopy(state)

    update = await agent_llm(state, model=graph_model, specs=tool_specs)

    assert update["answer"] == answer
    assert isinstance(update["messages"][0], AIMessage)
    assert update["messages"][0].text == answer
    assert update["agent_steps"] == 1
    assert update["tokens_used"] == 15
    assert update["token_usage_estimated"] is False
    assert update["agent_stop_reason"] is None
    assert update["route"] == "business"
    assert state == before
    request, = graph_responses["requests"]
    assert request["max_completion_tokens"] == 1024
    assert request["messages"][-1]["content"] == "查订单1001"
    assert {t["function"]["name"] for t in request["tools"]} == {
        "query_order", "query_product", "query_logistics", "query_faq", "transfer_human",
    }


@pytest.mark.anyio
async def test_agent_keeps_tool_request_out_of_final_answer(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [tool_response()]

    update = await agent_llm(agent_state(), model=graph_model, specs=tool_specs)

    assert update["answer"] == ""
    assert update["messages"][0].tool_calls[0]["args"] == {"order_id": "1001"}
    assert update["agent_stop_reason"] is None


@pytest.mark.anyio
async def test_agent_does_not_bind_registered_write_tools(graph_model, graph_responses, tool_specs):
    tool_specs["query_order"] = replace(tool_specs["query_order"], permission="write")
    graph_responses["items"] = [{"content": "请联系人工处理。"}]

    await agent_llm(agent_state(), model=graph_model, specs=tool_specs)

    assert "query_order" not in {t["function"]["name"] for t in graph_responses["requests"][0]["tools"]}


@pytest.mark.anyio
async def test_pre_retrieved_knowledge_is_numbered_without_fake_tool_messages(graph_model, graph_responses, tool_specs):
    state = agent_state("运费怎么算？", "商品咨询")
    hit = {"id": 7, "questions": "运费", "answer": "满99元包邮", "source_file": "规则.md", "section_path": "配送"}
    state["retrieval_result"] = RetrievalResult([hit], "matched", .9, .3, [{**hit, "answer": "不应进入请求的诊断"}])
    state["citations"] = [{"n": 1, "chunk_id": 7, "question": "运费", "answer": "满99元包邮",
                           "source_file": "规则.md", "section_path": "配送"}]
    state["evidence_sufficient"] = True
    graph_responses["items"] = [{"content": "满99元包邮。[1]"}]
    before = deepcopy(state)

    update = await agent_llm(state, model=graph_model, specs=tool_specs)

    assert update["citations"] == [{
        "n": 1, "chunk_id": 7, "question": "运费", "answer": "满99元包邮",
        "source_file": "规则.md", "section_path": "配送",
    }]
    request = graph_responses["requests"][0]
    evidence = json.loads(request["messages"][1]["content"])
    assert evidence["hits"] == update["citations"]
    assert "不应进入请求的诊断" not in json.dumps(request, ensure_ascii=False)
    assert not any(m["role"] == "tool" or m.get("tool_calls") for m in request["messages"])
    assert state == before


@pytest.mark.anyio
async def test_agent_rejects_knowledge_before_gate(graph_model, graph_responses, tool_specs):
    with pytest.raises(ValueError):
        await agent_llm(agent_state(intent="商品咨询"), model=graph_model, specs=tool_specs)
    assert graph_responses["requests"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("field,value,reason", [
    ("agent_steps", 6, "step_limit"),
])
async def test_budget_prevents_model_request(graph_model, graph_responses, field, value, reason, tool_specs):
    state = agent_state()
    state[field] = value

    update = await agent_llm(state, model=graph_model, specs=tool_specs)

    assert update["agent_stop_reason"] == reason
    assert not update.get("messages")
    assert graph_responses["requests"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("tokens_used", [6000, 10_000, 100_000])
async def test_history_trimming_uses_context_window_not_accumulated_usage(
    monkeypatch, graph_model, graph_responses, tokens_used, tool_specs,
):
    monkeypatch.setattr(agent_module.settings, "model_context_window", 7000)
    state = agent_state()
    state["tokens_used"] = tokens_used
    state["messages"][:0] = [HumanMessage("earlier order " * 500), AIMessage("旧答复")]
    graph_responses["items"] = [{"content": "订单已签收。"}]

    update = await agent_llm(state, model=graph_model, specs=tool_specs)

    assert update["answer"] == "订单已签收。"
    request, = graph_responses["requests"]
    assert "earlier order" not in json.dumps(request["messages"], ensure_ascii=False)
    assert request["messages"][-1]["content"] == "查订单1001"


@pytest.mark.anyio
async def test_output_cap_uses_remaining_budget(monkeypatch, graph_model, graph_responses, tool_specs):
    monkeypatch.setattr(agent_module, "count_tokens", lambda *args, **kwargs: 100)
    monkeypatch.setattr(agent_module.settings, "max_model_output_tokens", 40)
    monkeypatch.setattr(agent_module.settings, "model_context_window", 130)
    state = agent_state()
    state["tokens_used"] = 11870
    graph_responses["items"] = [{"content": "请提供更多信息。"}]

    await agent_llm(state, model=graph_model, specs=tool_specs)

    assert graph_responses["requests"][0]["max_completion_tokens"] == 30


@pytest.mark.anyio
@pytest.mark.parametrize("tool_call,expected_stop", [(False, None), (True, "step_limit")])
async def test_last_model_step_accepts_final_answer_but_stops_new_tools(graph_model, graph_responses, tool_call, expected_stop, tool_specs):
    state = agent_state()
    state["agent_steps"] = 5
    graph_responses["items"] = [tool_response() if tool_call else {"content": "本次查询完成。"}]

    update = await agent_llm(state, model=graph_model, specs=tool_specs)

    assert update["agent_steps"] == 6
    assert update["agent_stop_reason"] == expected_stop


@pytest.mark.anyio
async def test_actual_usage_above_old_cost_limit_does_not_stop_tools(monkeypatch, graph_model, graph_responses, tool_specs):
    monkeypatch.setattr(agent_module, "count_tokens", lambda *args, **kwargs: 10)
    state = agent_state()
    state["tokens_used"] = 11900
    graph_responses["items"] = [{**tool_response(), "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200}}]

    update = await agent_llm(state, model=graph_model, specs=tool_specs)

    assert update["tokens_used"] == 12100
    assert update["agent_stop_reason"] is None


@pytest.mark.anyio
async def test_missing_usage_is_estimated_and_marked(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [{"content": "订单已发货。", "usage": None}]

    update = await agent_llm(agent_state(), model=graph_model, specs=tool_specs)

    assert update["tokens_used"] > 0
    assert update["token_usage_estimated"] is True


@pytest.mark.anyio
async def test_truncated_output_is_not_added_as_a_complete_message(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [{"content": "未完成的回答", "finish_reason": "length"}]

    update = await agent_llm(agent_state(), model=graph_model, specs=tool_specs)

    assert update["agent_stop_reason"] == "output_limit"
    assert update["agent_steps"] == 1
    assert update["tokens_used"] == 15
    assert not update.get("messages")
    assert update.get("answer", "") == ""


@pytest.mark.anyio
@pytest.mark.parametrize("invalid_tool", [False, True])
async def test_empty_or_invalid_tool_output_raises(graph_model, graph_responses, invalid_tool, tool_specs):
    response = tool_response() if invalid_tool else {"content": ""}
    if invalid_tool:
        response["tool_calls"][0]["function"]["arguments"] = "{bad json"
    graph_responses["items"] = [response]

    with pytest.raises(ValueError):
        await agent_llm(agent_state(), model=graph_model, specs=tool_specs)


@pytest.mark.anyio
@pytest.mark.parametrize("failure,error", [(httpx.ConnectError("private"), APIConnectionError), (httpx.ReadTimeout("private"), APITimeoutError)])
async def test_agent_service_errors_propagate(graph_model, graph_responses, failure, error, tool_specs):
    graph_responses["error"] = failure
    with pytest.raises(error):
        await agent_llm(agent_state(), model=graph_model, specs=tool_specs)


@pytest.mark.anyio
async def test_agent_authentication_error_propagates(graph_model, graph_responses, tool_specs):
    graph_responses["status"] = 401
    with pytest.raises(AuthenticationError):
        await agent_llm(agent_state(), model=graph_model, specs=tool_specs)


@pytest.mark.anyio
async def test_agent_real_task_cancellation_propagates(graph_model, graph_responses, tool_specs):
    graph_responses["pause"], graph_responses["started"] = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(agent_llm(agent_state(), model=graph_model, specs=tool_specs))
    await asyncio.wait_for(graph_responses["started"].wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.anyio
@pytest.mark.parametrize("finish_reason", [None, "content_filter", "tool_calls"])
async def test_agent_rejects_text_without_normal_completion(graph_model, graph_responses, finish_reason, tool_specs):
    graph_responses["items"] = [{"content": "不完整正文", "finish_reason": finish_reason}]
    with pytest.raises(ValueError):
        await agent_llm(agent_state(), model=graph_model, specs=tool_specs)


@pytest.mark.anyio
async def test_agent_accepts_valid_tools_with_stop_reason(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [{**tool_response(), "finish_reason": "stop"}]
    update = await agent_llm(agent_state(), model=graph_model, specs=tool_specs)
    assert update["messages"][0].tool_calls[0]["name"] == "query_order"
    assert update["answer"] == ""


@pytest.mark.anyio
async def test_agent_context_trims_past_dialogue_but_keeps_current_tool_chain(graph_model, graph_responses, tool_specs):
    state = agent_state("继续查商品库存")
    state["messages"] = [
        HumanMessage("很旧的内容" * 10000),
        AIMessage("旧回答" * 10000),
        HumanMessage("上一轮查询"),
        AIMessage("PRIVATE_PRELUDE", tool_calls=[{"name":"query_order","args":{},"id":"old","type":"tool_call"}]),
        ToolMessage("PRIVATE_OLD_RESULT", tool_call_id="old"),
        AIMessage("上一轮正常回答"),
        HumanMessage("继续查商品库存"),
        AIMessage("", tool_calls=[{"name":"query_order","args":{"order_id":"1001"},"id":"current","type":"tool_call"}]),
        ToolMessage("CURRENT_RESULT", tool_call_id="current"),
    ]
    graph_responses["items"] = [{"content": "商品有库存。"}]
    await agent_llm(state, model=graph_model, specs=tool_specs)
    messages = graph_responses["requests"][0]["messages"]
    assert [m["content"] for m in messages[1:]] == ["上一轮查询", "上一轮正常回答", "继续查商品库存", None, "CURRENT_RESULT"]
    assert messages[-1]["tool_call_id"] == "current"
    assert "PRIVATE_" not in json.dumps(messages)
