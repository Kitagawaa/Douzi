from unittest.mock import AsyncMock

import pytest

from app.core import query_rewrite
from scripts import evaluate_query_rewrite as ev


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.mark.anyio
async def test_unchanged_success_is_not_mislabeled_as_fallback(monkeypatch):
    monkeypatch.setattr(query_rewrite, 'rewrite', AsyncMock(return_value=
        query_rewrite.QueryRewriteResult(standard='运费多少？', expanded=[])))
    row = await ev.rewrite_with_trace('运费多少？')
    assert row['used_fallback'] is False
    assert row['standard'] == '运费多少？'


@pytest.mark.anyio
async def test_fallback_is_observed_from_log_not_text(monkeypatch):
    async def fallback(question):
        query_rewrite.logger.warning('问题改写失败，使用原话：%s', 'TimeoutError')
        return query_rewrite.QueryRewriteResult(standard=question, expanded=[])
    monkeypatch.setattr(query_rewrite, 'rewrite', fallback)
    row = await ev.rewrite_with_trace('运费多少？')
    assert row['used_fallback'] is True
    assert 'TimeoutError' in row['fallback_log']


@pytest.mark.anyio
async def test_paired_retrieval_keeps_standard_and_sparse_inputs_separate(monkeypatch):
    rewrite = AsyncMock(return_value=dict(standard='运费如何计算？', expanded=['邮费'],
                                         used_fallback=False, fallback_log=None, elapsed_ms=1))
    hits = [{'id': 1, 'score': .9, 'section_path': '运费', 'questions': '运费', 'answer': '满99包邮'}]
    recall = AsyncMock(return_value=hits)
    rank = AsyncMock(return_value=hits)
    monkeypatch.setattr(ev, 'rewrite_with_trace', rewrite)
    monkeypatch.setattr(ev.retrieval, '_recall_candidates', recall)
    monkeypatch.setattr(ev.retrieval, '_rerank_candidates', rank)
    row = await ev.evaluate_one(dict(question='邮费咋算？', reference_sections=[['运费']],
                                   answer_points=['满99包邮'], should_refuse=False))
    assert recall.await_args_list[0].args == ('邮费咋算？',)
    assert recall.await_args_list[1].args == ('运费如何计算？',)
    assert recall.await_args_list[1].kwargs == {'bm25_text': '运费如何计算？ 邮费'}
    assert rank.await_args_list[0].args[0] == '邮费咋算？'
    assert rank.await_args_list[1].args[0] == '运费如何计算？'
    assert row['original']['metrics']['recall_at_10'] == 1
    assert row['rewritten']['accepted'] is True
