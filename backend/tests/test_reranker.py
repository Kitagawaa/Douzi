import json

import httpx
import pytest

from app.core import reranker


@pytest.fixture
def anyio_backend():
    return 'asyncio'


def mock_api(monkeypatch, handler):
    factory = httpx.AsyncClient
    monkeypatch.setattr(reranker, '_client', lambda: factory(transport=httpx.MockTransport(handler)))


@pytest.mark.anyio
async def test_request_and_rank_mapping(monkeypatch):
    def handle(request):
        body = json.loads(request.content)
        assert str(request.url) == reranker.settings.rerank_base_url + '/rerank'
        assert request.headers['authorization'].startswith('Bearer ')
        assert body == dict(model='BAAI/bge-reranker-v2-m3', query='保修',
                            documents=['运费说明', '保修一年'], top_n=2, return_documents=False)
        return httpx.Response(200, json={'results': [
            {'index': 0, 'relevance_score': 0.1}, {'index': 1, 'relevance_score': 0.9}]})
    mock_api(monkeypatch, handle)
    assert await reranker.rerank(' 保修 ', ['运费说明', '保修一年']) == [
        {'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.1}]


@pytest.mark.anyio
@pytest.mark.parametrize('results', [[], [{'index': 2, 'relevance_score': 0.5}],
    [{'index': 0, 'relevance_score': float('inf')}],
    [{'index': 0, 'relevance_score': 'bad'}],
    [{'index': 0, 'relevance_score': 0.5}, {'index': 0, 'relevance_score': 0.4}]])
async def test_bad_response(monkeypatch, results):
    mock_api(monkeypatch, lambda _: httpx.Response(200, text=json.dumps({'results': results})))
    with pytest.raises(ValueError, match='Rerank'):
        await reranker.rerank('问题', ['一', '二'], top_n=2)


@pytest.mark.anyio
async def test_http_failure(monkeypatch):
    mock_api(monkeypatch, lambda _: httpx.Response(429))
    with pytest.raises(httpx.HTTPStatusError):
        await reranker.rerank('问题', ['正文'])


@pytest.mark.anyio
async def test_empty_and_invalid_inputs():
    assert await reranker.rerank('问题', []) == []
    for query, docs, top_n in [(' ', ['正文'], 1), ('问题', [' '], 1), ('问题', ['正文'], 0)]:
        with pytest.raises(ValueError):
            await reranker.rerank(query, docs, top_n=top_n)
