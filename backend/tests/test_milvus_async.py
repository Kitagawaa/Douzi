"""异步检索保留两路请求、分数映射与空集合处理。"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.knowledge_base import milvus_client as mc


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.mark.anyio
async def test_async_hybrid_keeps_rrf_requests_and_normalizes_hits():
    client = SimpleNamespace(
        query=AsyncMock(return_value=[{'count(*)': 2}]),
        hybrid_search=AsyncMock(return_value=[[{'id': 7, 'distance': .03}]]),
    )
    vector = [1.] + [0.] * 1023
    hits = await mc.search_hybrid_async(client, vector, 'BR100', 10)
    assert hits == [{'id': 7, 'score': .03}]
    args, kwargs = client.hybrid_search.call_args
    assert args == ('knowledge',)
    dense, sparse = kwargs['reqs']
    assert dense.anns_field == 'vector' and dense.data == [vector]
    assert sparse.anns_field == 'sparse' and sparse.data == ['BR100']
    assert dense.limit == sparse.limit == 50
    assert kwargs['limit'] == 10
    assert kwargs['ranker'].dict() == {'strategy': 'rrf', 'params': {'k': 60}}
    assert kwargs['consistency_level'] == 'Strong'
    assert kwargs['timeout'] == mc.TIMEOUT


@pytest.mark.anyio
async def test_async_empty_collection_skips_hybrid_search():
    client = SimpleNamespace(query=AsyncMock(return_value=[{'count(*)': 0}]), hybrid_search=AsyncMock())
    assert await mc.search_hybrid_async(client, [1.] + [0.] * 1023, 'BR100', 10) == []
    client.hybrid_search.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('field,query,metric', [('vector', [1.] + [0.] * 1023, 'COSINE'), ('sparse', 'BR100', 'BM25')])
async def test_async_single_search_preserves_field_and_metric(field, query, metric):
    client = SimpleNamespace(search=AsyncMock(return_value=[[{'id': 7, 'distance': .8}]]))
    assert await mc.search_single_async(client, query, 5, field=field) == [{'id': 7, 'score': .8}]
    client.search.assert_awaited_once_with(
        'knowledge', data=[query], anns_field=field, limit=5,
        search_params={'metric_type': metric}, consistency_level='Strong', timeout=mc.TIMEOUT,
    )
