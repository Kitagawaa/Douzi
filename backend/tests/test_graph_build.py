import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.db import low_confidence_repository
from app.graph.build import build_graph
from app.graph.state import initial_turn_state
from app.knowledge_base import retrieval
from app.tools import engine


@pytest.fixture
def anyio_backend():
    return "asyncio"


def classified(intent):
    return {"content": json.dumps({"intent": intent, "confidence": .95}, ensure_ascii=False)}


def tool_request(name, args, call_id):
    return {"content": "", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }]}


def turn(question):
    return initial_turn_state(user_id="user-1", conversation_id=None, message=question)


@pytest.mark.anyio
@pytest.mark.parametrize("intent,route,node,actions", [
    ("投诉", "complaint", "complaint_reply", [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {"ticket_type":"投诉", "description":"我要投诉"}}]),
    ("人工", "complaint", "complaint_reply", [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {"ticket_type":"咨询", "description":"帮我转人工"}}]),
    ("闲聊", "chitchat", "chitchat_reply", []),
    ("其他", "chitchat", "chitchat_reply", []),
])
async def test_graph_fixed_routes_only_call_classifier(graph_model, graph_responses, intent, route, node, actions, tool_specs):
    graph_responses["items"] = [classified(intent)]
    graph = build_graph(graph_model, specs=tool_specs)
    assert graph_responses["requests"] == []

    question = {"投诉": "我要投诉", "人工": "帮我转人工", "闲聊": "你好", "其他": "帮我写代码"}[intent]
    result = await graph.ainvoke(turn(question), config={"recursion_limit": 40})

    assert result["route"] == route
    assert result["suggested_actions"] == actions
    assert result["answer"] == result["messages"][-1].content
    assert result["agent_steps"] == 0
    assert [e["node"] for e in result["trace"]] == ["coref", "classify_intent", node]
    assert len(graph_responses["requests"]) == 1


@pytest.mark.anyio
async def test_business_graph_queries_logistics_without_forced_retrieval(monkeypatch, graph_model, graph_responses, tool_specs):
    search = AsyncMock()
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)
    graph_responses["items"] = [
        classified("物流"),
        tool_request("query_order", {"order_id": "1001"}, "order"),
        tool_request("query_logistics", {"tracking_no": "SF635299210266"}, "logistics"),
        {"content": "模拟查询：订单正在运输中。"},
    ]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("订单1001物流到哪了？"))

    search.assert_not_awaited()
    assert result["route"] == "business"
    assert result["agent_steps"] == 3
    assert result["tokens_used"] == 45
    assert [e["node"] for e in result["trace"]] == [
        "coref", "classify_intent", "agent_llm", "agent_tools",
        "agent_llm", "agent_tools", "agent_llm",
    ]
    order = json.loads(result["messages"][2].content)
    assert result["messages"][3].tool_calls[0]["args"] == {"tracking_no": order["tracking_no"]}
    assert json.loads(result["messages"][4].content)["current_location"] == "上海转运中心"
    # 第二次模型调用确实收到订单结果，之后才申请物流查询。
    order_observation = graph_responses["requests"][2]["messages"][-1]
    assert order_observation["tool_call_id"] == "order"
    assert json.loads(order_observation["content"])["tracking_no"] == order["tracking_no"]
    assert graph_responses["requests"][-1]["messages"][-1]["tool_call_id"] == "logistics"


@pytest.mark.anyio
async def test_graph_passes_order_product_name_to_next_tool(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [
        classified("订单"), tool_request("query_order", {"order_id": "1001"}, "order"),
        tool_request("query_product", {"product_name": "自动饮水机"}, "product"),
        {"content": "已查询订单商品的库存，以上为模拟数据。"},
    ]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("订单1001买的商品现在有多少库存？"))

    order = json.loads(result["messages"][2].content)
    product_call = result["messages"][3].tool_calls[0]
    assert product_call["args"]["product_name"] == order["product_name"]
    assert json.loads(graph_responses["requests"][2]["messages"][-1]["content"])["product_name"] == order["product_name"]
    assert result["agent_steps"] == 3
    assert sum(e["node"] == "agent_tools" for e in result["trace"]) == 2


@pytest.mark.anyio
async def test_knowledge_graph_answers_from_pre_retrieved_citations(monkeypatch, graph_model, graph_responses, tool_specs):
    hit = {"id": 7, "source_file": "配送.md", "section_path": "运费", "questions": "运费", "answer": "满99元包邮"}
    search = AsyncMock(return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit]))
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)
    graph_responses["items"] = [
        classified("商品咨询"), {"content": '{"useful":true,"reason":"证据明确"}'},
        {"content": "满99元包邮。[1]"},
    ]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("运费怎么算？"))

    search.assert_awaited_once_with("运费怎么算？", model=graph_model, threshold=.15)
    assert result["answer"] == "满99元包邮。[1]"
    assert result["citations"][0]["chunk_id"] == 7
    assert [e["node"] for e in result["trace"]] == ["coref", "classify_intent", "retrieve_knowledge", "confidence_check", "agent_llm"]
    assert json.loads(graph_responses["requests"][2]["messages"][1]["content"])["hits"] == result["citations"]


@pytest.mark.anyio
async def test_knowledge_graph_expands_once_before_search_and_keeps_citations(monkeypatch, graph_model, graph_responses, tool_specs):
    hit = {"id": 7, "source_file": "配送.md", "section_path": "运费", "questions": "运费", "answer": "满99元包邮"}
    search = AsyncMock(return_value=retrieval.RetrievalResult([hit], "matched", .9, .3, [hit]))
    monkeypatch.setattr(retrieval, "search_knowledge_result", search)
    graph_responses["items"] = [
        classified("商品咨询"), {"content": '{"terms":["邮费","配送费"]}'},
        {"content": '{"useful":true,"reason":"证据明确"}'},
        {"content": "满99元包邮。[1]"},
    ]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("运费怎么算？"))

    search.assert_awaited_once_with("运费怎么算？", 10, bm25_text="运费怎么算？ 邮费 配送费", threshold=.15)
    assert result["resolved_query"] == "运费怎么算？"
    assert result["messages"][0].content == "运费怎么算？"
    assert result["answer"] == "满99元包邮。[1]"
    assert result["citations"][0]["chunk_id"] == 7
    assert len(graph_responses["requests"]) == 4
    assert graph_responses["requests"][1]["stream"] is False


@pytest.mark.anyio
async def test_pre_retrieval_and_two_faq_rounds_share_first_snapshots(monkeypatch, graph_model, graph_responses, tool_specs):
    def result(hits):
        return retrieval.RetrievalResult(hits, "matched", .9, .3, hits)

    first = {"id": 7, "source_file": "规则.md", "section_path": "配送", "questions": "运费", "answer": "最初原文"}
    second, third = {**first, "id": 9, "answer": "第二主题"}, {**first, "id": 11, "answer": "第三主题"}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(side_effect=[
        result([first]), result([{**first, "answer": "重复的新快照"}, second]), result([second, third]),
    ]))
    graph_responses["items"] = [
        classified("商品咨询"), {"content": '{"useful":true,"reason":"证据明确"}'},
        tool_request("query_faq", {"keyword": "第二主题"}, "faq-1"),
        tool_request("query_faq", {"keyword": "第三主题"}, "faq-2"), {"content": "政策依据见引用。[1][2][3]"},
    ]

    state = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("运费和其他政策怎么规定？"))

    assert [(c["n"], c["chunk_id"], c["answer"]) for c in state["citations"]] == [(1, 7, "最初原文"), (2, 9, "第二主题"), (3, 11, "第三主题")]
    request = graph_responses["requests"][-1]
    assert json.loads(request["messages"][1]["content"])["hits"] == state["citations"][:1]
    tool_messages = [m for m in request["messages"] if m["role"] == "tool"]
    assert json.loads(tool_messages[0]["content"])["hits"] == state["citations"][:2]
    assert json.loads(tool_messages[1]["content"])["hits"] == state["citations"][1:]


@pytest.mark.anyio
@pytest.mark.parametrize("status,score", [("no_hit", None), ("low_score", .2)])
async def test_weak_knowledge_graph_bypasses_agent(monkeypatch, graph_model, graph_responses, status, score, tool_specs):
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=retrieval.RetrievalResult([], status, score, .3, [])))
    add = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", add)
    graph_responses["items"] = [classified("商品咨询")]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("未知商品退货规则？"))

    assert result["agent_steps"] == 0
    assert result["citations"] == []
    assert result["answer"] == result["messages"][-1].content
    assert result["trace"][-1]["node"] == "fallback_reply"
    assert len(graph_responses["requests"]) == 1
    add.assert_awaited_once()


@pytest.mark.anyio
async def test_followup_ends_turn_and_next_turn_keeps_history_but_resets_outputs(graph_model, graph_responses, tool_specs):
    graph_responses["items"] = [classified("订单"), {"content": "请提供订单号。"}]
    graph = build_graph(graph_model, specs=tool_specs)
    first = await graph.ainvoke(turn("帮我查订单"))
    assert len(first["messages"]) == 2
    assert first["messages"][-1].content == "请提供订单号。"
    graph_responses["items"] = [{"content": "查询订单1001"}, classified("订单"), tool_request("query_order", {"order_id": "1001"}, "order"), {"content": "模拟查询：订单已发货。"}]
    next_turn = initial_turn_state(user_id="user-1", conversation_id=None, message="1001", history=first["messages"])
    assert next_turn["agent_steps"] == next_turn["tokens_used"] == 0

    second = await graph.ainvoke(next_turn)

    assert second["agent_steps"] == 2
    assert second["tokens_used"] == 30
    assert [m.content for m in second["messages"][:3]] == ["帮我查订单", "请提供订单号。", "1001"]
    assert len(second["messages"]) == 6


@pytest.mark.anyio
async def test_step_limit_stops_sixth_tool_and_closes_pending_call(monkeypatch, graph_model, graph_responses, tool_specs):
    execute = AsyncMock(wraps=engine.execute_tool_calls)
    monkeypatch.setattr(engine, "execute_tool_calls", execute)
    graph_responses["items"] = [classified("订单"), *[
        tool_request("query_order", {"order_id": "1001"}, f"order-{i}") for i in range(6)
    ]]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("查订单1001"), config={"recursion_limit": 40})

    assert result["agent_steps"] == 6
    assert result["agent_stop_reason"] == "step_limit"
    assert execute.await_count == 5
    assert len(graph_responses["requests"]) == 7
    assert isinstance(result["messages"][-2], ToolMessage)
    assert result["messages"][-2].tool_call_id == "order-5"
    assert json.loads(result["messages"][-2].content)["error"]["code"] == "agent_stopped"
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["answer"] == result["messages"][-1].content


@pytest.mark.anyio
async def test_input_budget_stops_before_agent_model_request(monkeypatch, graph_model, graph_responses, tool_specs):
    from app.common.config import settings
    monkeypatch.setattr(settings, "model_context_window", 32_768)
    graph_responses["items"] = [classified("订单")]

    result = await build_graph(graph_model, specs=tool_specs).ainvoke(turn("查询订单" * 15000))

    assert result["agent_stop_reason"] == "context_limit"
    assert result["route"] == "business"
    assert result["agent_steps"] == 0
    assert result["trace"][-1]["node"] == "stop_reply"
    assert len(graph_responses["requests"]) == 1
