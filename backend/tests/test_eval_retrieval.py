import pytest


def test_evaluation_counts_misses_false_accepts_and_irrelevant_chunks():
    from scripts.eval_retrieval import summarize

    rows = [
        {"expected_paths": ["配送 / 运费"], "references": [
            {"section_path": "配送 / 运费", "score": 0.7},
            {"section_path": "售后", "score": 0.6},
        ]},
        {"expected_paths": ["退款"], "references": [{"section_path": "退款", "score": 0.4}]},
        {"expected_paths": [], "references": [{"section_path": "售后", "score": 0.5}]},
        {"expected_paths": [], "references": []},
    ]
    assert summarize(rows, 0.5) == {
        "threshold": 0.5, "positive_cases": 2, "hit_cases": 1, "missed_cases": 1,
        "negative_cases": 2, "false_accept_cases": 1,
        "retained_chunks": 3, "relevant_chunks": 1,
    }


def test_evaluation_rejects_empty_samples():
    from scripts.eval_retrieval import load_samples

    with pytest.raises(ValueError):
        load_samples("[]")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_eval_bypasses_configured_filter_and_closes_client(monkeypatch):
    from unittest.mock import AsyncMock
    from scripts import eval_retrieval

    search = AsyncMock(return_value=[{"section_path": "运费", "score": 0.4}])
    close = AsyncMock()
    monkeypatch.setattr(eval_retrieval.retrieval, "search_knowledge", search)
    monkeypatch.setattr(eval_retrieval.embeddings, "close_client", close)
    report = await eval_retrieval.run([{"question": "邮费", "expected_paths": ["运费"]}], 5, [0.5])
    search.assert_awaited_once_with("邮费", 5, min_score=-1)
    assert report["summary"][0]["missed_cases"] == 1
    assert report["results"][0]["references"][0]["score"] == 0.4
    close.assert_awaited_once()


@pytest.mark.anyio
async def test_eval_service_failure_is_not_a_no_hit_result(monkeypatch):
    from unittest.mock import AsyncMock
    from scripts import eval_retrieval

    monkeypatch.setattr(eval_retrieval.retrieval, "search_knowledge", AsyncMock(side_effect=ConnectionError()))
    close = AsyncMock()
    monkeypatch.setattr(eval_retrieval.embeddings, "close_client", close)
    with pytest.raises(ConnectionError):
        await eval_retrieval.run([{"question": "邮费", "expected_paths": ["运费"]}], 5, [0.5])
    close.assert_awaited_once()
