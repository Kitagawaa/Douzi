import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.core import query_rewrite as qr


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.fixture
def chain(monkeypatch):
    chain = SimpleNamespace(ainvoke=AsyncMock())
    factory = Mock()
    factory.return_value.with_structured_output.return_value = chain
    monkeypatch.setattr(qr, 'ChatOpenAI', factory)
    return chain


@pytest.mark.anyio
async def test_success_cleans_terms_and_keeps_prompt_in_module(chain):
    chain.ainvoke.return_value = qr.QueryRewriteResult(
        standard=' MH-LP100 超过7天还能退货吗？ ', expanded=['退货', ' ', '退货', '退回'])
    result = await qr.rewrite(' MH-LP100 超过7天还能退吗？ ')
    assert result.model_dump() == dict(standard='MH-LP100 超过7天还能退货吗？', expanded=['退货', '退回'])
    chain.ainvoke.assert_awaited_once_with([
        ('system', qr.PROMPT), ('human', 'MH-LP100 超过7天还能退吗？')])


@pytest.mark.anyio
@pytest.mark.parametrize('response', [
    {'standard': 'MH-LP100超过7天能退吗？', 'expanded': []},
    {'standard': 'MH-LP999超过17天能退吗？', 'expanded': []},
    {'standard': 'MH-LP999超过7天能退吗？', 'expanded': ['MH-LP200']},
    {'standard': 'MH-LP999超过7天能退吗？', 'expanded': ['30天退货']},
    None, {'standard': ' ', 'expanded': []},
    {'standard': '如何退货', 'expanded': '退款'},
])
async def test_unsafe_or_invalid_response_falls_back(chain, response):
    # 模拟结构化调用：合法数据返回 Pydantic 对象，非法数据在调用阶段抛错。
    def structured_response(_):
        return qr.QueryRewriteResult.model_validate(response)
    chain.ainvoke.side_effect = structured_response
    result = await qr.rewrite('MH-LP999超过7天能退吗？')
    assert result.model_dump() == dict(standard='MH-LP999超过7天能退吗？', expanded=[])


@pytest.mark.anyio
async def test_timeout_cancels_call_without_retry(chain):
    cancelled = asyncio.Event()
    async def slow(_):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    chain.ainvoke.side_effect = slow
    result = await qr.rewrite('运费多少？')
    assert result.standard == '运费多少？'
    assert result.expanded == []
    assert cancelled.is_set()
    chain.ainvoke.assert_awaited_once()


@pytest.mark.anyio
async def test_upstream_failure_falls_back(chain):
    chain.ainvoke.side_effect = ConnectionError('private service')
    result = await qr.rewrite('运费多少？')
    assert result.model_dump() == dict(standard='运费多少？', expanded=[])


@pytest.mark.anyio
async def test_cancellation_propagates(chain):
    chain.ainvoke.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await qr.rewrite('运费多少？')


@pytest.mark.anyio
async def test_blank_input_never_calls_model(chain):
    with pytest.raises(ValueError):
        await qr.rewrite(' \n ')
    chain.ainvoke.assert_not_awaited()


@pytest.mark.anyio
async def test_client_disables_sdk_retries(chain):
    chain.ainvoke.return_value = qr.QueryRewriteResult(standard='运费多少？', expanded=[])
    await qr.rewrite('运费多少？')
    assert qr.ChatOpenAI.call_args.kwargs == dict(api_key=qr.settings.chat_api_key,
        base_url=qr.settings.chat_base_url, model=qr.settings.chat_model,
        temperature=0, timeout=10, max_retries=0)
