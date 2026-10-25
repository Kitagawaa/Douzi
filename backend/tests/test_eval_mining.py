from importlib import import_module

from langchain_core.runnables import RunnableLambda
import pytest


def test_eval_checks_source_facts_extra_items_and_empty_results():
    evaluate = import_module("scripts.eval_mining").evaluate_result
    expected = [{"conversation_id": 1, "question_terms": ["邮费", "运费"], "answer_terms": ["99", "10"]}]
    valid = [{"conversation_id": 1, "question": "运费怎么算？", "answer": "满99元包邮，未满收10元。"}]
    assert evaluate(valid, expected) == []
    assert evaluate([{**valid[0], "conversation_id": 2}], expected)
    assert evaluate([{**valid[0], "answer": "满99元包邮。"}], expected)
    assert evaluate(valid + valid, expected)
    assert evaluate([], []) == []
    assert evaluate(valid, [])


def test_eval_fixture_has_positive_negative_and_multi_source_cases():
    module = import_module("scripts.eval_mining")
    samples = module.load_samples(module.DEFAULT_SAMPLES.read_text(encoding="utf-8"))
    assert len(samples) >= 10
    assert any(not s["expected"] for s in samples)
    assert any(len(s["conversations"]) > 1 for s in samples)
    with pytest.raises(ValueError):
        module.load_samples("[]")


def test_eval_does_not_accept_larger_numbers_as_expected_amounts():
    evaluate = import_module("scripts.eval_mining").evaluate_result
    actual = [{"conversation_id": 1, "question": "运费怎么算", "answer": "满199元包邮，未满收100元。"}]
    expected = [{"conversation_id": 1, "question_terms": ["运费"], "answer_terms": ["99", "10"]}]
    assert evaluate(actual, expected)


def test_eval_detects_removed_prohibition_and_retained_case_identifier():
    evaluate = import_module("scripts.eval_mining").evaluate_result
    expected = [{"conversation_id": 1, "question_terms": ["滤芯"], "answer_terms": ["清水"],
                 "answer_term_groups": [["不要使用洗涤剂", "不能使用洗涤剂"]]}]
    positive = [{"conversation_id": 1, "question": "滤芯怎么清洁", "answer": "用清水清洗，不要使用洗涤剂。"}]
    assert evaluate(positive, expected) == []
    assert evaluate([{**positive[0], "answer": "用清水和洗涤剂清洗。"}], expected)
    leaked = [{**positive[0], "answer": positive[0]["answer"] + "订单MH999。"}]
    assert evaluate(leaked, expected, forbidden_terms=["MH999"])


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_eval_service_failure_is_not_a_correct_empty_extraction():
    module = import_module("scripts.eval_mining")
    class FailedModel:
        def with_structured_output(self, *_args, **_kwargs):
            def fail(_):
                raise ConnectionError("模拟服务失败")
            return RunnableLambda(fail)
    sample = {"name": "空结果样例", "conversations": [{"conversation_id": 1, "messages": []}], "expected": []}
    report = await module.run([sample], FailedModel())
    assert report["passed"] == 0
    assert "ConnectionError" in report["results"][0]["errors"][0]
