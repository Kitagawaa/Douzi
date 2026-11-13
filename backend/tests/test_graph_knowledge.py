import asyncio
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from app.core import embeddings, reranker
from app.db import knowledge_repository, low_confidence_repository
from app.graph.nodes.confidence_check import confidence_check
from app.graph.nodes.fallback_reply import fallback_reply
from app.graph.nodes.retrieve_knowledge import retrieve_knowledge
from app.graph.routing import route_by_confidence, route_by_intent
from app.graph.state import ConversationState, initial_turn_state
from app.knowledge_base import retrieval


@pytest.fixture
def anyio_backend():
    return "asyncio"


def knowledge_state(intent="商品咨询"):
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="  那运费呢？  ")
    state["resolved_query"] = state["messages"][-1].content
    state["intent"] = intent
    return state


@pytest.mark.anyio
@pytest.mark.parametrize("intent", ["商品咨询"])
async def test_retrieve_knowledge_retrieves_resolved_question_and_preserves_evidence(monkeypatch, intent):
    result = retrieval.RetrievalResult([
        {"id": 1, "score": .9, "source_file": "规则.md", "section_path": "配送 / 运费",
         "questions": "运费", "answer": "满99元包邮"},
    ], "matched", .9, .3, [])
    result.retrieved_chunks = deepcopy(result.hits)
    search = AsyncMock(return_value=result)
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)
    state = knowledge_state(intent)
    state["resolved_query"] = "运费怎么算？"
    before = deepcopy(state)

    update = await retrieve_knowledge(state)

    search.assert_awaited_once_with("运费怎么算？", model=None, threshold=.15)
    assert update == {
        "route": "knowledge", "retrieval_result": result,
        "citations": [{"n": 1, "chunk_id": 1, "question": "运费", "answer": "满99元包邮",
                       "source_file": "规则.md", "section_path": "配送 / 运费"}],
        "trace": [*before["trace"], {"node": "retrieve_knowledge", "outcome": "matched"}],
    }
    assert state == before
    assert update["retrieval_result"].hits[0]["answer"] == "满99元包邮"


@pytest.mark.anyio
@pytest.mark.parametrize("status,score,sufficient,outcome", [
    ("matched", .3, True, "strong"),
    ("no_hit", None, False, "weak"),
    ("low_score", .29, False, "weak"),
])
async def test_confidence_check_uses_retrieval_decision_without_mutating_state(
    status, score, sufficient, outcome, graph_model, graph_responses,
):
    state = knowledge_state()
    hits = [{"questions": "运费", "answer": "满99元包邮"}] if sufficient else []
    state["retrieval_result"] = retrieval.RetrievalResult(hits, status, score, .3, hits)
    graph_responses["items"] = [{"content": '{"useful":true,"reason":"证据明确"}'}]
    before = deepcopy(state)

    update = await confidence_check(state, model=graph_model)

    assert update == {
        "evidence_sufficient": sufficient,
        "self_check_reason": None,
        "citations": [],
        "trace": [*before["trace"], {"node": "confidence_check", "outcome": outcome}],
    }
    assert state == before
    assert len(graph_responses["requests"]) == int(sufficient)


@pytest.mark.anyio
async def test_confidence_check_rejects_call_before_retrieval(graph_model):
    with pytest.raises(ValueError):
        await confidence_check(knowledge_state(), model=graph_model)


@pytest.mark.parametrize("sufficient,route", [(True, "agent"), (False, "fallback")])
def test_confidence_router_selects_expected_exit_without_mutation(sufficient, route):
    state = knowledge_state()
    state["evidence_sufficient"] = sufficient
    before = deepcopy(state)

    assert route_by_confidence(state) == route
    assert state == before


def test_confidence_router_requires_a_completed_check():
    with pytest.raises(ValueError):
        route_by_confidence(knowledge_state())


@pytest.mark.anyio
@pytest.mark.parametrize("status,score,reason", [
    ("no_hit", None, "无有效召回证据"),
    ("low_score", .29, "最高精排分低于门槛"),
])
async def test_fallback_records_original_question_and_returns_only_new_reply(monkeypatch, status, score, reason):
    add = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", add)
    chunks = [] if status == "no_hit" else [{
        "id": 9, "source_file": None, "section_path": None,
        "questions": "未确认的政策", "answer": "不可靠的证据", "score": .29,
    }]
    state = knowledge_state()
    state.update(
        resolved_query="改写后的运费问题", evidence_sufficient=False,
        retrieval_result=retrieval.RetrievalResult([], status, score, .37, chunks),
        suggested_actions=[{"type": "create_ticket"}],
    )
    before = deepcopy(state)

    update = await fallback_reply(state)

    add.assert_awaited_once_with(
        conversation_id=None, raw_question="  那运费呢？  ", source="retrieval_low_conf", reason=reason,
        top_score=score, threshold=.37,
        retrieved_chunks=[] if status == "no_hit" else [{
            "chunk_id": 9, "source_file": None, "section_path": "",
            "question": "未确认的政策", "answer": "不可靠的证据", "score": .29,
        }],
    )
    assert update["route"] == "knowledge"
    assert update["answer"].strip()
    assert len(update["messages"]) == 1
    assert isinstance(update["messages"][0], AIMessage)
    assert update["messages"][0].content == update["answer"]
    assert update["suggested_actions"] == [{"type": "transfer_human"}]
    assert update["trace"] == [*before["trace"], {"node": "fallback_reply", "outcome": "reply"}]
    assert state == before


@pytest.mark.anyio
@pytest.mark.parametrize("sufficient", [None, True])
async def test_fallback_rejects_unchecked_or_sufficient_evidence(monkeypatch, sufficient):
    add = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", add)
    state = knowledge_state()
    state["retrieval_result"] = retrieval.RetrievalResult([], "no_hit", None, .3, [])
    state["evidence_sufficient"] = sufficient

    with pytest.raises(ValueError):
        await fallback_reply(state)

    add.assert_not_awaited()


@pytest.mark.anyio
async def test_record_failure_does_not_block_fallback_or_expose_private_data(monkeypatch, caplog):
    monkeypatch.setattr(low_confidence_repository, "add_question", AsyncMock(side_effect=RuntimeError("private SQL")))
    state = knowledge_state()
    state["retrieval_result"] = retrieval.RetrievalResult([], "no_hit", None, .3, [])
    state["evidence_sufficient"] = False

    update = await fallback_reply(state)

    assert update["messages"][0].content == update["answer"]
    assert "RuntimeError" in caplog.text
    assert "private SQL" not in caplog.text
    assert "那运费呢" not in caplog.text


@pytest.mark.anyio
async def test_record_cancellation_propagates_without_fallback(monkeypatch):
    monkeypatch.setattr(low_confidence_repository, "add_question", AsyncMock(side_effect=asyncio.CancelledError()))
    state = knowledge_state()
    state["retrieval_result"] = retrieval.RetrievalResult([], "no_hit", None, .3, [])
    state["evidence_sufficient"] = False

    with pytest.raises(asyncio.CancelledError):
        await fallback_reply(state)


@pytest.mark.anyio
@pytest.mark.parametrize("intent", ["订单", "物流", "售后", "投诉", "闲聊"])
async def test_retrieve_knowledge_rejects_nonknowledge_intents_before_search(monkeypatch, intent):
    search = AsyncMock()
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)

    with pytest.raises(ValueError):
        await retrieve_knowledge(knowledge_state(intent))

    search.assert_not_awaited()


@pytest.mark.anyio
async def test_retrieve_knowledge_requires_prepared_question_before_search(monkeypatch):
    search = AsyncMock()
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)
    state = knowledge_state()
    state["resolved_query"] = " "

    with pytest.raises(ValueError):
        await retrieve_knowledge(state)

    search.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("error", [ConnectionError, TimeoutError, asyncio.CancelledError])
async def test_retrieve_knowledge_propagates_failure_without_updating_state(monkeypatch, error):
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(side_effect=error()))
    state = knowledge_state()
    before = deepcopy(state)

    with pytest.raises(error):
        await retrieve_knowledge(state)

    assert state == before


def knowledge_branch(model):
    # 只组装本次知识分支；agent 出口停在交接前，不用假 Agent 生成答案。
    builder = StateGraph(ConversationState)
    for name, node in (
        ("retrieve_knowledge", retrieve_knowledge),
        ("confidence_check", partial(confidence_check, model=model)), ("fallback_reply", fallback_reply),
    ):
        builder.add_node(name, node)
    builder.add_conditional_edges(START, route_by_intent, {
        "knowledge": "retrieve_knowledge", "refund_flow": END, "business": END, "complaint": END, "chitchat": END,
    })
    builder.add_edge("retrieve_knowledge", "confidence_check")
    builder.add_conditional_edges("confidence_check", route_by_confidence, {
        "agent": END, "fallback": "fallback_reply",
    })
    builder.add_edge("fallback_reply", END)
    return builder.compile()


@pytest.mark.anyio
@pytest.mark.parametrize("score,status,sufficient", [
    (None, "no_hit", False), (.149, "low_score", False),
    (.15, "matched", True), (.151, "matched", True),
])
async def test_knowledge_branch_runs_real_threshold_before_any_answer(monkeypatch, score, status, sufficient, graph_model, graph_responses):
    graph_responses["items"] = [{"content": '{"terms":[]}'}]
    if sufficient:
        graph_responses["items"].append({"content": '{"useful":true,"reason":"证据明确"}'})
    monkeypatch.setattr(retrieval, "get_chat_model", lambda: graph_model)
    monkeypatch.setattr(embeddings, "embed_query", AsyncMock(return_value=[.1] * 1024))
    monkeypatch.setattr(retrieval, "_search_hits", AsyncMock(return_value=[] if score is None else [{"id": 1, "score": .01}]))
    monkeypatch.setattr(knowledge_repository, "get_vectorized_chunks_by_ids", AsyncMock(return_value={
        1: SimpleNamespace(source_file="规则.md", category="配送", section_path="运费", questions="运费", answer="满99元包邮"),
    }))
    monkeypatch.setattr(reranker, "rerank", AsyncMock(return_value=[{"index": 0, "relevance_score": score}]))
    add = AsyncMock()
    monkeypatch.setattr(low_confidence_repository, "add_question", add)
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="运费怎么算？")
    state["intent"] = "商品咨询"
    state["resolved_query"] = state["messages"][-1].content

    result = await knowledge_branch(graph_model).ainvoke(state)

    assert result["retrieval_result"].status == status
    assert result["retrieval_result"].threshold == .15
    assert result["evidence_sufficient"] is sufficient
    assert len(graph_responses["requests"]) == 1 + int(sufficient)
    assert result["route"] == "knowledge"
    assert [entry["node"] for entry in result["trace"]] == [
        "retrieve_knowledge", "confidence_check", *([] if sufficient else ["fallback_reply"]),
    ]
    if sufficient:
        assert result["answer"] == ""
        assert len(result["messages"]) == 1
        assert result["retrieval_result"].hits[0]["source_file"] == "规则.md"
        assert result["retrieval_result"].hits[0]["answer"] == "满99元包邮"
        add.assert_not_awaited()
    else:
        assert len(result["messages"]) == 2
        assert result["messages"][-1].content == result["answer"]
        assert result["retrieval_result"].hits == []
        add.assert_awaited_once()
        assert add.call_args.kwargs["raw_question"] == "运费怎么算？"
        assert add.call_args.kwargs["top_score"] == score
        assert add.call_args.kwargs["threshold"] == .15
        chunks = add.call_args.kwargs["retrieved_chunks"]
        assert [(chunk["answer"], chunk["score"]) for chunk in chunks] == (
            [] if score is None else [("满99元包邮", score)]
        )


@pytest.mark.anyio
@pytest.mark.parametrize("intent,should_retrieve", [
    ("商品咨询", True), ("退款退货", False), ("订单", False), ("物流", False),
    ("售后", False), ("投诉", False), ("闲聊", False),
])
async def test_only_knowledge_routes_enter_retrieval_and_gate(monkeypatch, intent, should_retrieve, graph_model, graph_responses):
    hits = [{"id": 1, "questions": "运费", "answer": "满99元包邮"}]
    search = AsyncMock(return_value=retrieval.RetrievalResult(hits, "matched", .9, .3, hits))
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", search)
    graph_responses["items"] = [{"content": '{"useful":true,"reason":"证据明确"}'}]
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="测试问题")
    state["intent"] = intent
    state["resolved_query"] = state["messages"][-1].content

    result = await knowledge_branch(graph_model).ainvoke(state)

    if should_retrieve:
        search.assert_awaited_once_with("测试问题", model=None, threshold=.15)
        assert result["evidence_sufficient"] is True
    else:
        search.assert_not_awaited()
        assert result["retrieval_result"] is result["evidence_sufficient"] is None
        assert result["trace"] == []
    assert len(graph_responses["requests"]) == int(should_retrieve)
