import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from app.db import low_confidence_repository
from app.graph.nodes.agent_tools import agent_tools
from app.graph.nodes.stop_reply import stop_reply
from app.graph.routing import route_after_agent
from app.graph.state import initial_turn_state
from app.knowledge_base import retrieval
from app.tools import engine, registry


@pytest.fixture
def anyio_backend():
    return "asyncio"


def tool_state(calls, question="查订单1001"):
    state = initial_turn_state(user_id="user-1", conversation_id=None, message=question)
    state["messages"].append(AIMessage("", tool_calls=calls))
    return state


def call(name="query_order", args=None, call_id="order-1"):
    return {"name": name, "args": args if args is not None else {"order_id": "1001"}, "id": call_id, "type": "tool_call"}


@pytest.mark.anyio
@pytest.mark.parametrize('intent', ['商品咨询', '订单', '物流', '退款退货', '售后'])
async def test_handoff_does_not_require_order_or_policy_evidence(intent, tool_specs):
    state = tool_state([call('transfer_human', {}, 'handoff')])
    state['intent'] = intent
    before = deepcopy(state)
    update = await agent_tools(state, specs=tool_specs)
    assert update['messages'][0].status == 'success'
    assert update['suggested_actions'] == [{'type':'transfer_human'}]
    assert state == before


@pytest.mark.anyio
async def test_handoff_action_is_not_duplicated(tool_specs):
    state = tool_state([call('transfer_human', {}, 'handoff')])
    state['suggested_actions'] = [{'type':'transfer_human'}]
    update = await agent_tools(state, specs=tool_specs)
    assert update['suggested_actions'] == [{'type':'transfer_human'}]


@pytest.mark.anyio
@pytest.mark.parametrize('intent,ticket_type', [('退款退货', '退款'), ('售后', '售后')])
async def test_ticket_tool_returns_form_draft_without_writing(monkeypatch, intent, ticket_type, tool_specs):
    from app.db import conversation_repository
    from app.tools.builtin.orders import MOCK_ORDERS

    create = AsyncMock()
    monkeypatch.setattr(conversation_repository, 'create_ticket', create)
    state = tool_state([call('show_ticket_form', {}, 'ticket')], question='这单有质量问题，需要处理')
    state.update(intent=intent, resolved_query='饮水机有质量问题，需要处理',
                 order_id='1001', order_data=MOCK_ORDERS[0],
                 retrieval_result=retrieval.RetrievalResult([{'id':7}], 'matched', .9, .3, []))
    before = deepcopy(state)

    update = await agent_tools(state, specs=tool_specs)

    assert update['messages'][0].status == 'success'
    assert update['suggested_actions'] == [{'type':'create_ticket', 'draft':{
        'ticket_type':ticket_type, 'order_id':'1001', 'description':'饮水机有质量问题，需要处理',
    }}]
    assert state == before
    create.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('intent,status,order', [('订单', 'matched', True),
    ('退款退货', 'no_hit', True), ('售后', 'low_score', True), ('退款退货', 'matched', False)])
async def test_ticket_tool_does_not_offer_form_without_order_and_evidence(intent, status, order, tool_specs):
    from app.tools.builtin.orders import MOCK_ORDERS

    state = tool_state([call('show_ticket_form', {}, 'ticket')])
    state.update(intent=intent, order_id='1001' if order else None,
                 order_data=MOCK_ORDERS[0] if order else None,
                 retrieval_result=retrieval.RetrievalResult([{'id':7}] if status == 'matched' else [], status, .9, .3, []))
    update = await agent_tools(state, specs=tool_specs)
    assert update['messages'][0].status == 'error'
    assert not update.get('suggested_actions')


@pytest.mark.anyio
async def test_tools_execute_reads_but_block_write_and_unknown_calls_in_order(monkeypatch, tool_specs):
    writes = []

    @tool
    async def create_ticket(order_id: str) -> dict:
        """测试用写操作。"""
        writes.append(order_id)
        return {"created": True}

    spec = replace(registry.get_tool_spec("query_order"), name="create_ticket", tool=create_ticket, permission="write")
    tool_specs["create_ticket"] = spec
    state = tool_state([
        call(), call("create_ticket", call_id="write"),
        call("missing", call_id="unknown"), call("query_logistics", {"tracking_no": "SF635299210266"}, call_id="logistics"),
    ])
    before = deepcopy(state)

    update = await agent_tools(state, specs=tool_specs)

    assert [m.tool_call_id for m in update["messages"]] == ["order-1", "write", "unknown", "logistics"]
    assert [m.status for m in update["messages"]] == ["success", "error", "error", "success"]
    assert json.loads(update["messages"][0].content)["order_id"] == "1001"
    assert json.loads(update["messages"][1].content)["error"]["code"] == "tool_not_allowed"
    assert json.loads(update["messages"][2].content)["error"]["code"] == "unknown_tool"
    assert writes == []
    assert state == before


@pytest.mark.anyio
@pytest.mark.parametrize("ids", [("same", "same"), ("", "valid")])
async def test_invalid_call_ids_are_rejected_before_execution(monkeypatch, ids, tool_specs):
    execute = AsyncMock()
    monkeypatch.setattr(engine, "execute_tool_calls", execute)
    state = tool_state([call(call_id=ids[0]), call(call_id=ids[1])])

    with pytest.raises(ValueError):
        await agent_tools(state, specs=tool_specs)

    execute.assert_not_awaited()


@pytest.mark.anyio
async def test_normal_tool_argument_error_is_returned_to_model(tool_specs):
    update = await agent_tools(tool_state([call(args={"order_id": " "})]), specs=tool_specs)
    assert update["messages"][0].status == "error"
    assert json.loads(update["messages"][0].content)["error"]["code"] == "invalid_arguments"


@pytest.mark.anyio
async def test_tool_execution_cancellation_propagates(monkeypatch, tool_specs):
    monkeypatch.setattr(engine, "execute_tool_calls", AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await agent_tools(tool_state([call()]), specs=tool_specs)


@pytest.mark.anyio
async def test_faq_round_continues_existing_citations_and_keeps_artifact(monkeypatch, tool_specs):
    hit = {"id": 7, "source_file": "规则.md", "section_path": "配送", "questions": "运费", "answer": "新快照", "score": .9}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=retrieval.RetrievalResult(
        [hit, {**hit, "id": 9}], "matched", .9, .3, [hit, {**hit, "id": 9}],
    )))
    state = tool_state([call("query_faq", {"keyword": "运费"}, "faq")])
    state["citations"] = [{"n": 1, "chunk_id": 7, "source_file": "规则.md", "section_path": "配送", "question": "运费", "answer": "首次快照"}]
    before = deepcopy(state)

    update = await agent_tools(state, specs=tool_specs)

    assert [(c["n"], c["chunk_id"], c["answer"]) for c in update["citations"]] == [(1, 7, "首次快照"), (2, 9, "新快照")]
    assert json.loads(update["messages"][0].content)["hits"] == update["citations"]
    assert [(chunk["chunk_id"], chunk["score"]) for chunk in update["messages"][0].artifact["retrieved_chunks"]] == [
        (7, .9), (9, .9),
    ]
    assert state == before


@pytest.mark.anyio
@pytest.mark.parametrize("write_failure", [False, True])
async def test_weak_faq_records_current_human_text_and_does_not_block_tools(monkeypatch, caplog, write_failure, tool_specs):
    hit = {"id": 7, "source_file": "规则.md", "section_path": "配送", "questions": "运费", "answer": "私有证据", "score": .2}
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=retrieval.RetrievalResult(
        [], "low_score", .2, .3, [hit],
    )))
    add = AsyncMock(side_effect=RuntimeError("private SQL") if write_failure else None)
    monkeypatch.setattr(low_confidence_repository, "add_question", add)
    state = tool_state([call("query_faq", {"keyword": "改写后的运费问题"}, "faq")], question="  本轮用户原话  ")

    update = await agent_tools(state, specs=tool_specs)

    add.assert_awaited_once_with(
        conversation_id=None, raw_question="  本轮用户原话  ", reason="最高精排分低于门槛",
        top_score=.2, threshold=.3, retrieved_chunks=[{
            "chunk_id": 7, "source_file": "规则.md", "section_path": "配送", "question": "运费", "answer": "私有证据", "score": .2,
        }],
    )
    assert update["citations"] == []
    assert json.loads(update["messages"][0].content)["hits"] == []
    assert update["messages"][0].artifact["low_confidence"]["top_score"] == .2
    assert all(private not in caplog.text for private in ("private SQL", "本轮用户原话", "私有证据"))


def test_stop_closes_pending_calls_without_executing_tools(monkeypatch):
    execute = AsyncMock()
    monkeypatch.setattr(engine, "execute_tool_calls", execute)
    state = tool_state([call(), call("query_logistics", {"tracking_no": "SF635299210266"}, call_id="logistics")])
    state["agent_stop_reason"] = "context_limit"
    state["suggested_actions"] = [{"type": "create_ticket"}]
    before = deepcopy(state)

    update = stop_reply(state)

    assert [m.tool_call_id for m in update["messages"][:-1]] == ["order-1", "logistics"]
    assert all(m.status == "error" and json.loads(m.content)["error"]["code"] == "agent_stopped" for m in update["messages"][:-1])
    assert update["messages"][-1].content == update["answer"]
    assert update["suggested_actions"] == [{"type": "transfer_human"}]
    assert update["trace"][-1] == {"node": "stop_reply", "outcome": "context_limit"}
    assert state == before
    execute.assert_not_called()


def test_stop_after_completed_tool_only_adds_one_final_message():
    state = tool_state([call()])
    state["messages"].append(ToolMessage("结果", tool_call_id="order-1"))
    state["agent_stop_reason"] = "step_limit"

    update = stop_reply(state)

    assert len(update["messages"]) == 1
    assert isinstance(update["messages"][0], AIMessage)


@pytest.mark.parametrize("ids", [("same", "same"), ("", "valid")])
def test_stop_rejects_call_ids_that_cannot_be_paired(ids):
    state = tool_state([call(call_id=ids[0]), call(call_id=ids[1])])
    state["agent_stop_reason"] = "step_limit"
    with pytest.raises(ValueError):
        stop_reply(state)


@pytest.mark.parametrize("reason,calls,route", [(None, False, "end"), (None, True, "agent_tools"), ("context_limit", True, "stop_reply")])
def test_route_after_agent_selects_next_node_without_mutation(reason, calls, route):
    state = tool_state([call()] if calls else [])
    state["agent_stop_reason"] = reason
    before = deepcopy(state)
    assert route_after_agent(state) == route
    assert state == before
