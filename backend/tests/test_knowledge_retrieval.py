import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.api import kb
from app.core import embeddings
from app.db import knowledge_repository
from app.knowledge_base import retrieval
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_search_api_validates_and_returns_references(monkeypatch):
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(kb.retrieval, "search_knowledge", search)
    client = TestClient(app)
    response = client.post("/api/kb/search", json={"question": " 邮费 ", "top_k": 2})
    assert response.status_code == 200
    assert response.json() == {"references": []}
    search.assert_awaited_once_with("邮费", 2)
    for payload in ({"question": " "}, {"question": "邮费", "top_k": 0}, {"question": "邮费", "top_k": 11}):
        assert client.post("/api/kb/search", json=payload).status_code == 422


def test_search_api_hides_upstream_error(monkeypatch):
    monkeypatch.setattr(kb.retrieval, "search_knowledge", AsyncMock(side_effect=ConnectionError("private Milvus address")))
    response = TestClient(app).post("/api/kb/search", json={"question": "邮费"})
    assert response.status_code == 502
    assert "private" not in response.text


def test_standalone_knowledge_answer_endpoint_is_removed():
    client = TestClient(app)
    assert "/api/kb/ask" not in client.get("/openapi.json").json()["paths"]
    assert client.post("/api/kb/ask", json={"question": "邮费是多少？"}).status_code == 404


@pytest.mark.anyio
@pytest.mark.parametrize('score,kept', [(0.29, False), (0.3, True), (0.31, True)])
async def test_rerank_mapping_and_batch_gate(monkeypatch, score, kept):
    from app.core import reranker
    monkeypatch.setattr(embeddings, 'embed_query', AsyncMock(return_value=[0.1] * 1024))
    calls = []
    async def recall(*args, **kwargs):
        calls.append((args, kwargs))
        return [{'id': 1, 'score': .03}, {'id': 99, 'score': .02}, {'id': 2, 'score': .01}]
    monkeypatch.setattr(retrieval, '_search_hits', recall)
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={
        i: SimpleNamespace(source_file='a', category='分类', section_path='章节', questions=f'问题{i}', answer=f'答案{i}')
        for i in (1, 2)}))
    rank = AsyncMock(return_value=[{'index': 1, 'relevance_score': score}, {'index': 0, 'relevance_score': .01}])
    monkeypatch.setattr(reranker, 'rerank', rank)
    monkeypatch.setattr(retrieval, 'RERANK_MIN_SCORE', .3)
    result = await retrieval.search_knowledge(' 问题 ', top_k=2)
    assert calls[0][0][2] == 50
    rank.assert_awaited_once_with('问题', ['分类\n问题1\n答案1', '分类\n问题2\n答案2'], top_n=2)
    assert [r['id'] for r in result] == ([2, 1] if kept else [])
    if kept:
        assert result[0]['score_type'] == 'RERANK'
        assert result[0]['rrf_score'] == .01
        assert result[0]['answer'] == '答案2'


@pytest.mark.anyio
async def test_rerank_empty_skips_model(monkeypatch):
    from app.core import reranker
    monkeypatch.setattr(embeddings, 'embed_query', AsyncMock(return_value=[.1] * 1024))
    monkeypatch.setattr(retrieval, '_search_hits', AsyncMock(return_value=[]))
    rank = AsyncMock()
    monkeypatch.setattr(reranker, 'rerank', rank)
    assert await retrieval.search_knowledge('问题') == []
    rank.assert_not_awaited()


@pytest.mark.anyio
async def test_rerank_failure_propagates_and_default_limit(monkeypatch):
    from app.core import reranker
    monkeypatch.setattr(embeddings, 'embed_query', AsyncMock(return_value=[.1] * 1024))
    monkeypatch.setattr(retrieval, '_search_hits', AsyncMock(return_value=[{'id': 1, 'score': .03}]))
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={
        1: SimpleNamespace(source_file='a', category='', section_path='', questions='问题', answer='答案')}))
    rank = AsyncMock(side_effect=TimeoutError('rerank unavailable'))
    monkeypatch.setattr(reranker, 'rerank', rank)
    with pytest.raises(TimeoutError):
        await retrieval.search_knowledge('问题')
    assert rank.call_args.kwargs['top_n'] == 1


@pytest.mark.anyio
async def test_rerank_default_top_ten(monkeypatch):
    from app.core import reranker
    monkeypatch.setattr(embeddings, 'embed_query', AsyncMock(return_value=[.1] * 1024))
    monkeypatch.setattr(retrieval, '_search_hits', AsyncMock(return_value=[{'id': i, 'score': .03} for i in range(12)]))
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={
        i: SimpleNamespace(source_file='a', category='', section_path='', questions=str(i), answer='答案') for i in range(12)}))
    rank = AsyncMock(return_value=[{'index': i, 'relevance_score': .9} for i in range(10)])
    monkeypatch.setattr(reranker, 'rerank', rank)
    result = await retrieval.search_knowledge('问题')
    assert len(result) == 10
    assert len(rank.call_args.args[1]) == 12
    assert rank.call_args.kwargs['top_n'] == 10


@pytest.mark.anyio
async def test_blank_question_skips_embedding(monkeypatch):
    embed = AsyncMock()
    monkeypatch.setattr(embeddings, 'embed_query', embed)
    assert await retrieval.search_knowledge(' ') == []
    embed.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('strategy,score_type', [('vector', 'COSINE'), ('bm25', 'BM25'), ('hybrid', 'RRF')])
async def test_comparison_modes_skip_rerank_and_keep_raw_scores(monkeypatch, strategy, score_type):
    from app.core import reranker
    embed = AsyncMock(return_value=[.1] * 1024)
    rank = AsyncMock()
    monkeypatch.setattr(embeddings, 'embed_query', embed)
    monkeypatch.setattr(reranker, 'rerank', rank)
    calls = []
    async def recall(*args, **kwargs):
        calls.append(args)
        return [{'id': 2, 'score': .01}, {'id': 99, 'score': .001}]
    monkeypatch.setattr(retrieval, '_search_hits', recall)
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={
        2: SimpleNamespace(source_file='a', category='', section_path='章节', questions='问题', answer='当前正文')}))
    result = await retrieval.search_knowledge(' 问题 ', top_k=3, strategy=strategy)
    assert [(r['id'], r['score'], r['score_type']) for r in result] == [(2, .01, score_type)]
    assert calls[0][1:] == ('问题', 3, strategy)
    rank.assert_not_awaited()
    if strategy == 'bm25':
        embed.assert_not_awaited()
    else:
        embed.assert_awaited_once_with('问题')


@pytest.mark.anyio
async def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match='策略'):
        await retrieval.search_knowledge('问题', strategy='invalid')


def test_default_rerank_threshold_is_point_three():
    assert retrieval.RERANK_MIN_SCORE == .3


@pytest.mark.anyio
@pytest.mark.parametrize('strategy', ['vector', 'bm25', 'hybrid', 'hybrid_rerank'])
async def test_expanded_text_is_only_used_for_sparse_search(monkeypatch, strategy):
    from unittest.mock import Mock
    from app.core import reranker
    vector = [.1] * 1024
    embed = AsyncMock(return_value=vector)
    rank = AsyncMock(return_value=[{'index': 0, 'relevance_score': .9}])
    client = Mock()
    client.has_collection = AsyncMock(return_value=True)
    client.close = AsyncMock()
    hits = [{'id': 1, 'score': .02}]
    single = AsyncMock(return_value=hits)
    hybrid = AsyncMock(return_value=hits)
    monkeypatch.setattr(embeddings, 'embed_query', embed)
    monkeypatch.setattr(reranker, 'rerank', rank)
    monkeypatch.setattr(retrieval.milvus_client, 'get_async_client', lambda: client)
    monkeypatch.setattr(retrieval.milvus_client, 'search_single_async', single)
    monkeypatch.setattr(retrieval.milvus_client, 'search_hybrid_async', hybrid)
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={
        1: SimpleNamespace(source_file='a', category='', section_path='运费', questions='运费', answer='满99包邮')}))
    result = await retrieval.search_knowledge(' 运费如何计算？ ', top_k=1, strategy=strategy,
                                            bm25_text=' 运费如何计算？ 邮费 配送费 ')
    assert result[0]['id'] == 1
    if strategy == 'bm25':
        embed.assert_not_awaited()
        assert single.call_args.args[1] == '运费如何计算？ 邮费 配送费'
        assert single.call_args.kwargs['field'] == 'sparse'
    else:
        embed.assert_awaited_once_with('运费如何计算？')
        if strategy == 'vector':
            assert single.call_args.args[1] == vector
            assert single.call_args.kwargs['field'] == 'vector'
        else:
            assert hybrid.call_args.args[1:3] == (vector, '运费如何计算？ 邮费 配送费')
    if strategy == 'hybrid_rerank':
        rank.assert_awaited_once_with('运费如何计算？', ['\n运费\n满99包邮'], top_n=1)
        assert hybrid.call_args.args[3] == retrieval.FUSION_K
    else:
        rank.assert_not_awaited()
    client.close.assert_awaited_once()


@pytest.mark.anyio
async def test_blank_bm25_text_is_rejected_before_embedding(monkeypatch):
    embed = AsyncMock()
    monkeypatch.setattr(embeddings, 'embed_query', embed)
    with pytest.raises(ValueError, match='bm25_text'):
        await retrieval.search_knowledge('运费多少？', bm25_text=' \n ')
    embed.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('score,status', [(.29, 'low_score'), (.30, 'matched'), (.31, 'matched')])
async def test_result_keeps_pre_gate_snapshot_and_actual_threshold(monkeypatch, score, status):
    from app.core import reranker
    monkeypatch.setattr(retrieval, 'RERANK_MIN_SCORE', .3)
    recall = AsyncMock(return_value=[
        {'id': 1, 'score': .02, 'category': '分类', 'questions': '问题', 'answer': '原文'},
    ])
    rank = AsyncMock(return_value=[{'index': 0, 'relevance_score': score}])
    monkeypatch.setattr(retrieval, '_recall_candidates', recall)
    monkeypatch.setattr(reranker, 'rerank', rank)
    result = await retrieval.search_knowledge_result(' 问题 ', top_k=1, bm25_text='问题 关键词')
    assert result.status == status
    assert result.top_score == score
    assert result.threshold == .3
    assert result.retrieved_chunks == [
        {'id': 1, 'score': score, 'score_type': 'RERANK', 'rrf_score': .02,
         'category': '分类', 'questions': '问题', 'answer': '原文'},
    ]
    assert result.hits == (result.retrieved_chunks if status == 'matched' else [])
    recall.assert_awaited_once_with('问题', bm25_text='问题 关键词')
    rank.assert_awaited_once_with('问题', ['分类\n问题\n原文'], top_n=1)


@pytest.mark.anyio
@pytest.mark.parametrize('hits', [[], [{'id': 99, 'score': .02}]])
async def test_result_no_valid_candidates_has_no_score_or_snapshot(monkeypatch, hits):
    from app.core import reranker
    monkeypatch.setattr(embeddings, 'embed_query', AsyncMock(return_value=[.1]))
    monkeypatch.setattr(retrieval, '_search_hits', AsyncMock(return_value=hits))
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={}))
    rank = AsyncMock()
    monkeypatch.setattr(reranker, 'rerank', rank)
    result = await retrieval.search_knowledge_result('问题')
    assert result.status == 'no_hit'
    assert result.hits == result.retrieved_chunks == []
    assert result.top_score is None
    rank.assert_not_awaited()


@pytest.mark.anyio
async def test_result_rejects_blank_input_before_recall(monkeypatch):
    recall = AsyncMock()
    monkeypatch.setattr(retrieval, '_recall_candidates', recall)
    with pytest.raises(ValueError, match='空白'):
        await retrieval.search_knowledge_result(' \n ')
    recall.assert_not_awaited()


@pytest.mark.anyio
async def test_missing_collection_is_service_error_and_closes_client(monkeypatch):
    from unittest.mock import Mock
    client = Mock()
    client.has_collection = AsyncMock(return_value=False)
    client.close = AsyncMock()
    monkeypatch.setattr(retrieval.milvus_client, 'get_async_client', lambda: client)
    with pytest.raises(RuntimeError, match='集合'):
        await retrieval._search_hits([.1], '问题', 10)
    client.close.assert_awaited_once()


@pytest.mark.anyio
async def test_result_propagates_upstream_failure(monkeypatch):
    monkeypatch.setattr(retrieval, '_recall_candidates', AsyncMock(side_effect=ConnectionError('offline')))
    with pytest.raises(ConnectionError):
        await retrieval.search_knowledge_result('问题')


@pytest.mark.anyio
@pytest.mark.parametrize('failure', [None, ConnectionError('offline'), asyncio.CancelledError()])
async def test_async_search_closes_client_on_success_error_and_cancel(monkeypatch, failure):
    from unittest.mock import Mock
    client = SimpleNamespace(has_collection=AsyncMock(return_value=True), close=AsyncMock())
    factory = Mock(return_value=client)
    search = AsyncMock(return_value=[{'id': 1, 'score': .02}], side_effect=failure)
    monkeypatch.setattr(retrieval.milvus_client, 'get_async_client', factory)
    monkeypatch.setattr(retrieval.milvus_client, 'search_hybrid_async', search)
    if failure is None:
        assert await retrieval._search_hits([.1], '问题', 10) == [{'id': 1, 'score': .02}]
    else:
        with pytest.raises(type(failure)):
            await retrieval._search_hits([.1], '问题', 10)
    client.close.assert_awaited_once()


@pytest.mark.anyio
async def test_light_expansion_only_changes_bm25_and_preserves_question(monkeypatch, graph_model, graph_responses):
    from app.core import reranker
    question = 'MH-LP50不支持5GHz时，能用2.4GHz远程控制吗？'
    graph_responses['items'] = [{'content': '{"terms":[" App控制 ","远程操控","App控制"]}'}]
    embed = AsyncMock(return_value=[.1])
    recall = AsyncMock(return_value=[{'id': 1, 'score': .02}])
    rank = AsyncMock(return_value=[{'index': 0, 'relevance_score': .9}])
    monkeypatch.setattr(embeddings, 'embed_query', embed)
    monkeypatch.setattr(retrieval, '_search_hits', recall)
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value={
        1: SimpleNamespace(source_file='说明.md', category='', section_path='', questions='控制', answer='说明'),
    }))
    monkeypatch.setattr(reranker, 'rerank', rank)

    result = await retrieval.search_knowledge_with_expansion(question, top_k=1, model=graph_model)

    assert result.status == 'matched'
    embed.assert_awaited_once_with(question)
    assert recall.call_args.kwargs['bm25_text'] == question + ' App控制 远程操控'
    rank.assert_awaited_once_with(question, ['\n控制\n说明'], top_n=1)
    request, = graph_responses['requests']
    assert request['messages'][-1] == {'role': 'user', 'content': question}
    assert request['stream'] is False
    assert request['response_format']['type'] == 'json_schema'


@pytest.mark.anyio
@pytest.mark.parametrize('item', [
    {'content': '{"terms":[]}'},
    {'content': '不是JSON'},
    {'content': '{"terms":[""]}'},
    {'content': '{"terms":["一","二","三","四"]}'},
    {'content': '{"terms":["邮费"],"answer":"自行回答"}'},
    {'content': '{"terms":["邮费"]}', 'finish_reason': 'length'},
])
async def test_empty_or_invalid_expansion_uses_original_question(monkeypatch, graph_model, graph_responses, item):
    graph_responses['items'] = [item]
    expected = retrieval.RetrievalResult([], 'no_hit', None, .3, [])
    search = AsyncMock(return_value=expected)
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)

    result = await retrieval.search_knowledge_with_expansion(' 邮费怎么算？ ', top_k=2, model=graph_model)

    assert result is expected
    search.assert_awaited_once_with('邮费怎么算？', 2, bm25_text=None)


@pytest.mark.anyio
async def test_expansion_timeout_falls_back_without_waiting_for_model(monkeypatch, graph_model, graph_responses):
    graph_responses.update(pause=asyncio.Event(), started=asyncio.Event())
    monkeypatch.setattr(retrieval, 'EXPANSION_TIMEOUT_SECONDS', .01)
    search = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)

    await retrieval.search_knowledge_with_expansion('邮费', model=graph_model)

    assert graph_responses['started'].is_set()
    search.assert_awaited_once_with('邮费', 10, bm25_text=None)


@pytest.mark.anyio
async def test_expansion_connection_failure_falls_back(monkeypatch, graph_model, graph_responses):
    graph_responses['error'] = ConnectionError('offline')
    search = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)

    await retrieval.search_knowledge_with_expansion('邮费', model=graph_model)

    search.assert_awaited_once_with('邮费', 10, bm25_text=None)


@pytest.mark.anyio
async def test_expansion_cancel_does_not_start_retrieval(monkeypatch, graph_model, graph_responses):
    graph_responses.update(pause=asyncio.Event(), started=asyncio.Event())
    search = AsyncMock()
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    task = asyncio.create_task(retrieval.search_knowledge_with_expansion('邮费', model=graph_model))
    await asyncio.wait_for(graph_responses['started'].wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    search.assert_not_awaited()


@pytest.mark.anyio
async def test_expanded_search_propagates_retrieval_error(monkeypatch, graph_model, graph_responses):
    graph_responses['items'] = [{'content': '{"terms":["邮费"]}'}]
    search = AsyncMock(side_effect=ConnectionError('Milvus unavailable'))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    with pytest.raises(ConnectionError, match='Milvus'):
        await retrieval.search_knowledge_with_expansion('运费', model=graph_model)
    search.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize('question,top_k', [(' ', 10), ('运费', 0), ('运费', True)])
async def test_expansion_validates_input_before_model(question, top_k, graph_model, graph_responses):
    with pytest.raises(ValueError):
        await retrieval.search_knowledge_with_expansion(question, top_k, model=graph_model)
    assert graph_responses['requests'] == []


@pytest.mark.anyio
async def test_expansion_uses_configured_model_when_not_supplied(monkeypatch, graph_model, graph_responses):
    graph_responses['items'] = [{'content': '{"terms":["邮费"]}'}]
    monkeypatch.setattr(retrieval, 'get_chat_model', lambda: graph_model)
    search = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    await retrieval.search_knowledge_with_expansion('运费')
    search.assert_awaited_once_with('运费', 10, bm25_text='运费 邮费')


@pytest.mark.anyio
async def test_expansion_does_not_append_generated_numbers_or_model_names(monkeypatch, graph_model, graph_responses):
    graph_responses['items'] = [{'content': '{"terms":["5G Wi-Fi","MH-LP100","无线网络"]}'}]
    search = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    question = 'MH-LP50支持5GHz Wi-Fi吗？'

    await retrieval.search_knowledge_with_expansion(question, model=graph_model)

    search.assert_awaited_once_with(question, 10, bm25_text=question + ' 无线网络')


@pytest.mark.anyio
async def test_multi_query_merges_candidates_then_reranks_once(monkeypatch, graph_model, graph_responses):
    from app.core import reranker
    queries = ['质量问题退货条件', '拆封商品退货限制', '质量问题退货运费']
    graph_responses['items'] = [{'content': json.dumps({'queries': queries}, ensure_ascii=False)}]
    embed = AsyncMock(side_effect=[[.1], [.2], [.3]])
    recall = AsyncMock(side_effect=[
        [{'id': 1, 'score': .03}, {'id': 2, 'score': .02}],
        [{'id': 2, 'score': .05}, {'id': 3, 'score': .01}],
        [{'id': 4, 'score': .02}, {'id': 1, 'score': .01}],
    ])
    saved = {i: SimpleNamespace(source_file='政策.md', category='政策', section_path=f'条款{i}',
                                questions=f'问题{i}', answer=f'答案{i}') for i in range(1, 5)}
    rank = AsyncMock(return_value=[{'index': 3, 'relevance_score': .94}, {'index': 1, 'relevance_score': .82}])
    monkeypatch.setattr(embeddings, 'embed_query', embed)
    monkeypatch.setattr(retrieval, '_search_hits', recall)
    monkeypatch.setattr(knowledge_repository, 'get_vectorized_chunks_by_ids', AsyncMock(return_value=saved))
    monkeypatch.setattr(reranker, 'rerank', rank)
    light = AsyncMock(side_effect=AssertionError('多 Query 不应再次轻扩词'))
    monkeypatch.setattr(retrieval, 'search_knowledge_with_expansion', light)
    question = '这单拆封后发现质量问题，我要退货。'
    context = '订单1001，已签收；商品MH-LP50。'

    result = await retrieval.search_knowledge_multi_query(question, 2, context=context, model=graph_model)

    assert result.status == 'matched'
    assert result.top_score == .94
    assert result.threshold == retrieval.RERANK_MIN_SCORE
    assert [hit['id'] for hit in result.hits] == [4, 2]
    assert result.hits == result.retrieved_chunks
    assert result.hits[0]['source_file'] == '政策.md'
    assert [call.args[0] for call in embed.await_args_list] == queries
    assert [call.args[1] for call in recall.await_args_list] == queries
    assert all(call.args[2] == retrieval.FUSION_K for call in recall.await_args_list)
    assert all(call.kwargs['bm25_text'] is None for call in recall.await_args_list)
    rank.assert_awaited_once_with(question + '\n已知上下文：' + context,
        [f'政策\n问题{i}\n答案{i}' for i in range(1, 5)], top_n=2)
    light.assert_not_awaited()
    request, = graph_responses['requests']
    assert question in request['messages'][-1]['content']
    assert context in request['messages'][-1]['content']
    assert request['response_format']['type'] == 'json_schema'
    assert request['stream'] is False


@pytest.mark.anyio
@pytest.mark.parametrize('item', [
    {'content': '{"queries":[]}'},
    {'content': '{"queries":["退货条件","退货运费"]}'},
    {'content': '{"queries":["一","二","三","四"]}'},
    {'content': '{"queries":["退货条件"," 退货条件 ","退货运费"]}'},
    {'content': '{"queries":["退货条件"," ","退货运费"]}'},
    {'content': json.dumps({'queries': ['字' * 301, '条件', '运费']})},
    {'content': '{"queries":["一","二","三"],"answer":"可以退"}'},
    {'content': '没有返回JSON'},
    {'content': '{"queries":["一","二","三"]}', 'finish_reason': 'length'},
])
async def test_invalid_multi_query_fallback_preserves_question_and_context(monkeypatch, graph_model, graph_responses, item):
    graph_responses['items'] = [item]
    expected = retrieval.RetrievalResult([], 'no_hit', None, .3, [])
    fallback = AsyncMock(return_value=expected)
    recall = AsyncMock()
    monkeypatch.setattr(retrieval, 'search_knowledge_result', fallback)
    monkeypatch.setattr(retrieval, '_recall_candidates', recall)

    result = await retrieval.search_knowledge_multi_query(' 我要退货 ', 2, context='订单1001', model=graph_model)

    assert result is expected
    fallback.assert_awaited_once_with('我要退货\n已知上下文：订单1001', 2)
    recall.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('failure', ['timeout', 'connection'])
async def test_multi_query_generation_failure_falls_back(monkeypatch, graph_model, graph_responses, failure):
    if failure == 'timeout':
        graph_responses.update(pause=asyncio.Event(), started=asyncio.Event())
        monkeypatch.setattr(retrieval, 'MULTI_QUERY_TIMEOUT_SECONDS', .01)
    else:
        graph_responses['error'] = ConnectionError('offline')
    fallback = AsyncMock(return_value=retrieval.RetrievalResult([], 'no_hit', None, .3, []))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', fallback)

    await retrieval.search_knowledge_multi_query('维修商品', model=graph_model)

    fallback.assert_awaited_once_with('维修商品', 10)


@pytest.mark.anyio
async def test_cancel_multi_query_generation_does_not_start_search(monkeypatch, graph_model, graph_responses):
    graph_responses.update(pause=asyncio.Event(), started=asyncio.Event())
    fallback, recall = AsyncMock(), AsyncMock()
    monkeypatch.setattr(retrieval, 'search_knowledge_result', fallback)
    monkeypatch.setattr(retrieval, '_recall_candidates', recall)
    task = asyncio.create_task(retrieval.search_knowledge_multi_query('维修商品', model=graph_model))
    await asyncio.wait_for(graph_responses['started'].wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    fallback.assert_not_awaited()
    recall.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('stage', ['recall', 'rerank'])
@pytest.mark.parametrize('error', [ConnectionError, TimeoutError, asyncio.CancelledError])
async def test_multi_query_search_failures_propagate(monkeypatch, graph_model, graph_responses, stage, error):
    from app.core import reranker
    graph_responses['items'] = [{'content': '{"queries":["维修条件","维修流程","维修费用"]}'}]
    hit = {'id': 1, 'category': '', 'questions': '保修', 'answer': '原文', 'score': .02}
    recall = AsyncMock(return_value=[hit], side_effect=error() if stage == 'recall' else None)
    rank = AsyncMock(side_effect=error())
    fallback = AsyncMock()
    monkeypatch.setattr(retrieval, '_recall_candidates', recall)
    monkeypatch.setattr(reranker, 'rerank', rank)
    monkeypatch.setattr(retrieval, 'search_knowledge_result', fallback)
    with pytest.raises(error):
        await retrieval.search_knowledge_multi_query('我要维修', model=graph_model)
    fallback.assert_not_awaited()
    if stage == 'recall':
        rank.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('score,status', [(None, 'no_hit'), (.29, 'low_score'), (.30, 'matched')])
async def test_multi_query_uses_common_evidence_gate(monkeypatch, graph_model, graph_responses, score, status):
    from app.core import reranker
    graph_responses['items'] = [{'content': '{"queries":["维修条件","维修流程","维修费用"]}'}]
    hits = [] if score is None else [{'id': 1, 'category': '', 'questions': '保修', 'answer': '原文', 'score': .02}]
    monkeypatch.setattr(retrieval, '_recall_candidates', AsyncMock(return_value=hits))
    rank = AsyncMock(return_value=[{'index': 0, 'relevance_score': score}])
    monkeypatch.setattr(reranker, 'rerank', rank)
    # 独立入口与轻扩词入口一样，未传 model 时使用当前配置的模型。
    monkeypatch.setattr(retrieval, 'get_chat_model', lambda: graph_model)

    result = await retrieval.search_knowledge_multi_query('我要维修')

    assert result.status == status
    assert result.top_score == score
    assert result.threshold == retrieval.RERANK_MIN_SCORE
    assert len(result.hits) == (1 if status == 'matched' else 0)
    assert len(result.retrieved_chunks) == (0 if score is None else 1)
    if score is None:
        rank.assert_not_awaited()
    else:
        rank.assert_awaited_once_with('我要维修', ['\n保修\n原文'], top_n=1)


@pytest.mark.anyio
@pytest.mark.parametrize('question,top_k', [(' ', 10), ('我要退货', 0), ('我要退货', True)])
async def test_multi_query_validates_input_before_model(question, top_k, graph_model, graph_responses):
    with pytest.raises(ValueError):
        await retrieval.search_knowledge_multi_query(question, top_k, model=graph_model)
    assert graph_responses['requests'] == []
