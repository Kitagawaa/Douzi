import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from scripts import evaluate_answers as ev
from scripts import answer_evaluation_prompts as prompts


@pytest.fixture
def anyio_backend():
    return 'asyncio'


def sample():
    return dict(case_id='policy-001', category='policy', question='退货？',
                should_refuse=False, answer_points=['7 天无理由'], reference_sections=[['退货']])


def hits():
    return [dict(id=i, questions=f'问题{i}', answer='支持退货', section_path='退货', score=.2) for i in range(5)]


def test_evidence_mapping_and_no_ground_truth_leak():
    evidence = ev.prepare_evidence(hits())
    assert [r['id'] for r in evidence] == [0, 2, 4, 3, 1]
    assert [r['n'] for r in evidence] == [1, 2, 3, 4, 5]
    messages = prompts.answer_messages('退货？', evidence)
    assert '7 天无理由' not in str(messages)
    assert prompts.answer_messages('退货？', [])[-1][1].find('无可用证据') >= 0


def test_judge_coverage_requires_each_point_once():
    result = prompts.Coverage.model_validate({'points': [{'index': 0, 'covered': True, 'reason': '支持'}]})
    assert ev.coverage_score(result, ['7天']) == 1
    with pytest.raises(ValueError):
        ev.coverage_score(result, ['7天', '完好'])


@pytest.mark.anyio
async def test_json_schema_judge_retries_empty_result():
    verdict = prompts.Faithfulness(faithful=True, reason="有证据")
    call = AsyncMock(side_effect=[None, verdict])
    judge = SimpleNamespace(with_structured_output=Mock(return_value=SimpleNamespace(ainvoke=call)))
    runner = ev.Evaluator(judge, judge, judge_method="json_schema")

    assert await runner.judge_faithfulness("退货？", [], "未找到依据") == verdict
    judge.with_structured_output.assert_called_once_with(prompts.Faithfulness, method="json_schema", stream=False)
    assert call.await_count == 2


def test_snapshot_must_match_dataset(tmp_path):
    data = tmp_path / 'questions.jsonl'
    data.write_text(json.dumps(sample(), ensure_ascii=False)+'\n')
    report = tmp_path / 'retrieval.json'
    report.write_text(json.dumps({'complete': True, 'configuration': {'dataset_sha256': 'wrong'},
                                 'results': []}))
    with pytest.raises(ValueError, match='哈希'):
        ev.load_inputs(data, report)


@pytest.mark.anyio
async def test_generation_failure_is_not_success_or_zero_score(tmp_path):
    runner = ev.Evaluator(AsyncMock(), AsyncMock(), {}, tmp_path / 'checkpoint.json')
    runner.model.ainvoke.side_effect = RuntimeError('private service')
    row = await runner.evaluate(sample(), 'vector', hits())
    assert row['answer'] is None
    assert row['coverage'] is None
    assert row['errors'][0]['stage'] == 'generation'
    assert row['errors'][0]['type'] == 'RuntimeError'


@pytest.mark.anyio
async def test_checkpoint_keeps_answer_when_judge_retries(tmp_path, monkeypatch):
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content='支持退货')))
    runner = ev.Evaluator(model, AsyncMock(), {'model': 'test'}, tmp_path/'checkpoint.json')
    judge = AsyncMock(side_effect=RuntimeError('judge unavailable'))
    monkeypatch.setattr(runner, 'judge_result', judge)
    row = await runner.evaluate(sample(), 'vector', hits())
    assert row['answer'] == '支持退货'
    assert row['coverage'] is None
    judge.side_effect = None
    judge.return_value = prompts.Coverage(points=[prompts.Point(index=0, covered=True, reason='支持')])
    row = await runner.evaluate(sample(), 'vector', hits())
    assert row['coverage']['score'] == 1
    model.ainvoke.assert_awaited_once()
    assert row['errors'] == []


@pytest.mark.anyio
async def test_empty_tool_hits_do_not_imply_answer_refusal(tmp_path, monkeypatch):
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content='可以退款，保证当天到账。')))
    runner = ev.Evaluator(model, AsyncMock(), {}, tmp_path/'checkpoint.json')
    tool = AsyncMock(return_value={'hits': [], 'message': '未找到知识'})
    monkeypatch.setattr(ev, 'query_faq', SimpleNamespace(ainvoke=tool))
    monkeypatch.setattr(runner, 'judge_result', AsyncMock(return_value=prompts.Refusal(
        correct_refusal=False, reason='没有依据却给出了到账保证')))
    s = {**sample(), 'should_refuse': True, 'answer_points': [], 'reference_sections': []}
    row = await runner.absent(s)
    summary = ev.summarize([row])
    assert summary['tool_refusal']['score'] == 1
    assert summary['answer_refusal']['score'] == 0
    await runner.absent(s)
    tool.assert_awaited_once()
    model.ainvoke.assert_awaited_once()


def test_failed_scores_are_missing_not_zero():
    row = dict(**sample(), strategy='hybrid_rerank', answer=None, coverage=None,
               faithfulness=None, refusal=None, tool_output=None, errors=[{'stage': 'generation'}])
    result = ev.summarize([row])
    assert result['coverage']['hybrid_rerank']['overall'] == dict(score=None, evaluated=0, requested=1)
    assert result['faithfulness']['score'] is None
    assert result['failed_jobs'] == 1


def test_checkpoint_rejects_different_model(tmp_path):
    path = tmp_path/'checkpoint.json'
    first = ev.Evaluator(None, None, {'model': 'a'}, path)
    first.save()
    with pytest.raises(ValueError, match='配置'):
        ev.Evaluator(None, None, {'model': 'b'}, path)
