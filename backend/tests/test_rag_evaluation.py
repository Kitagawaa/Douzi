from unittest.mock import AsyncMock

import pytest

from scripts import evaluate_rag as evaluation


def test_multi_source_metrics_use_groups_and_exact_paths():
    sample = dict(reference_sections=[['甲 / 规则', '甲 / 别名'], ['乙 / 参数']],
                  answer_points=['7 天', '不承诺到账'], should_refuse=False)
    hits = [dict(section_path='甲 / 规则附录', questions='', answer='无'),
            dict(section_path='甲 / 别名', questions='', answer='7天'),
            dict(section_path='乙 / 参数', questions='', answer='不承诺到账')]
    result = evaluation.measure(sample, hits)
    assert result['recall_at_5'] == 1
    assert result['mrr'] == pytest.approx((1/2 + 1/3) / 2)
    assert result['evidence_coverage'] == 1
    assert evaluation.measure(sample, hits[:2])['recall_at_10'] == .5


def test_absent_questions_do_not_inflate_retrieval_scores():
    row = evaluation.measure(dict(reference_sections=[], answer_points=[], should_refuse=True), [])
    assert row['recall_at_10'] is None
    assert row['mrr'] is None


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.mark.anyio
async def test_evaluation_shares_hybrid_candidates_and_separates_gate(monkeypatch):
    sample = dict(case_id='x', category='policy', question='问题', reference_sections=[['甲']],
                  answer_points=['正文'], should_refuse=False)
    hits = [dict(id=1, section_path='甲', questions='问题', answer='正文', score=.02)]
    recall = AsyncMock(return_value=hits)
    rank = AsyncMock(return_value=[{**hits[0], 'score': .1, 'score_type': 'RERANK'}])
    monkeypatch.setattr(evaluation.retrieval, '_recall_candidates', recall)
    monkeypatch.setattr(evaluation.retrieval, '_rerank_candidates', rank)
    monkeypatch.setattr(evaluation.settings, 'retrieval_rerank_min_score', .5)
    row = await evaluation.evaluate_one(sample)
    assert recall.await_count == 3
    rank.assert_awaited_once_with('问题', hits, 10)
    assert row['strategies']['hybrid_rerank']['metrics']['recall_at_10'] == 1
    assert row['strategies']['hybrid_rerank']['gate']['accepted'] is False


@pytest.mark.anyio
async def test_failed_case_is_not_scored_as_zero(monkeypatch):
    monkeypatch.setattr(evaluation, 'evaluate_one', AsyncMock(side_effect=ConnectionError('private endpoint')))
    sample = dict(case_id='x', category='policy', question='问题')
    report = await evaluation.run([sample], concurrency=1)
    assert report['errors'] == [{'case_id': 'x', 'category': 'policy', 'error_type': 'ConnectionError'}]
    assert report['completed'] == 0
    assert report['summary']['vector']['overall']['recall_at_10'] is None
