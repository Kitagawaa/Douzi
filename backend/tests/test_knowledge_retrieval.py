import asyncio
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
