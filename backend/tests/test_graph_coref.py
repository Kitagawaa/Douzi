import asyncio
from copy import deepcopy
from importlib import import_module

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.graph.nodes.coref import coref
from app.graph.state import initial_turn_state


@pytest.fixture
def anyio_backend():
    return 'asyncio'


def turn(question='它到哪了？', history=()):
    return initial_turn_state(user_id='user-1', conversation_id=1, message=question, history=history)


@pytest.mark.anyio
async def test_no_history_preserves_raw_question_without_calling_model(graph_model, graph_responses):
    state = turn('  订单1001到哪了？\n')
    update = await coref(state, model=graph_model)
    assert update == {'resolved_query': state['messages'][-1].content,
                      'trace': [{'node': 'coref', 'outcome': 'passthrough'}]}
    assert graph_responses['requests'] == []


@pytest.mark.anyio
async def test_history_rewrite_updates_only_resolved_query_and_trace(graph_model, graph_responses):
    state = turn(history=[HumanMessage('查订单1001'), AIMessage('订单已发货')])
    state['trace'] = [{'node': 'previous', 'outcome': 'ok'}]
    before = deepcopy(state)
    graph_responses['items'] = [{'content': '订单1001到哪了？'}]
    update = await coref(state, model=graph_model)
    assert state == before
    assert update == {'resolved_query': '订单1001到哪了？', 'trace': [
        {'node': 'previous', 'outcome': 'ok'}, {'node': 'coref', 'outcome': 'rewrite'}]}
    request, = graph_responses['requests']
    assert request['stream'] is False
    assert 'tools' not in request
    assert [m['role'] for m in request['messages']] == ['system', 'user']
    assert request['messages'][-1]['content'] == (
        '最近对话：\n用户：查订单1001\n客服：订单已发货\n\n'
        '当前用户消息：它到哪了？\n\n补全后的用户消息：'
    )


@pytest.mark.anyio
async def test_complete_question_keeps_original_whitespace(graph_model, graph_responses):
    state = turn('  MH-LP50超过7天还能退吗？\n', [HumanMessage('查订单1001'), AIMessage('已发货')])
    graph_responses['items'] = [{'content': 'MH-LP50超过7天还能退吗？'}]
    update = await coref(state, model=graph_model)
    assert update['resolved_query'] == state['messages'][-1].content
    assert update['trace'][-1]['outcome'] == 'passthrough'


@pytest.mark.anyio
async def test_history_filters_internal_messages_and_keeps_recent_window(graph_model, graph_responses):
    history = [HumanMessage(f'问题{i}') if i % 2 == 0 else AIMessage(f'回复{i}') for i in range(10)]
    history += [SystemMessage('内部指令'),
                AIMessage('工具申请', tool_calls=[{'name': 'query_order', 'args': {}, 'id': 't'}]),
                ToolMessage('内部结果', tool_call_id='t'),
                AIMessage('错误工具申请', invalid_tool_calls=[{'name': 'x', 'args': '{', 'id': 'bad', 'error': 'invalid'}]),
                HumanMessage(' ')]
    graph_responses['items'] = [{'content': '它到哪了？'}]
    await coref(turn(history=history), model=graph_model)
    content = graph_responses['requests'][0]['messages'][-1]['content']
    assert content == ('最近对话：\n用户：问题4\n客服：回复5\n用户：问题6\n客服：回复7\n'
                       '用户：问题8\n客服：回复9\n\n当前用户消息：它到哪了？\n\n补全后的用户消息：')


@pytest.mark.anyio
@pytest.mark.parametrize('reply', [{'content': ''}, {'content': '  '},
                                  {'content': '半截输出', 'finish_reason': 'length'}])
async def test_invalid_reply_falls_back_to_raw_question(graph_model, graph_responses, reply):
    state = turn(history=[HumanMessage('订单1001')])
    graph_responses['items'] = [reply]
    update = await coref(state, model=graph_model)
    assert update['resolved_query'] == '它到哪了？'
    assert update['trace'][-1]['outcome'] == 'fallback'


@pytest.mark.anyio
async def test_model_failure_falls_back(graph_model, graph_responses):
    graph_responses['status'] = 503
    update = await coref(turn(history=[HumanMessage('订单1001')]), model=graph_model)
    assert update['resolved_query'] == '它到哪了？'
    assert update['trace'][-1]['outcome'] == 'fallback'


@pytest.mark.anyio
async def test_timeout_falls_back_but_cancellation_propagates(monkeypatch, graph_model, graph_responses):
    module = import_module('app.graph.nodes.coref')
    monkeypatch.setattr(module.settings, 'coref_timeout', .02)
    graph_responses.update(started=asyncio.Event(), pause=asyncio.Event())
    state = turn(history=[HumanMessage('订单1001')])
    update = await coref(state, model=graph_model)
    assert update['trace'][-1]['outcome'] == 'fallback'
    monkeypatch.setattr(module.settings, 'coref_timeout', 10)
    graph_responses['started'].clear()
    task = asyncio.create_task(coref(state, model=graph_model))
    await asyncio.wait_for(graph_responses['started'].wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.anyio
@pytest.mark.parametrize('messages', [[], [AIMessage('旧回答')], [HumanMessage(' \n')],
    [HumanMessage(content=[{'type': 'text', 'text': '列表内容'}])],
    [HumanMessage('旧问题'), AIMessage('旧回答')]])
async def test_coref_rejects_invalid_current_question(graph_model, messages):
    state = turn()
    state['messages'] = messages
    with pytest.raises(ValueError):
        await coref(state, model=graph_model)
