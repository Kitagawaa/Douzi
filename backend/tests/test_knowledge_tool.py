import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.knowledge_base import retrieval
from app.tools.engine import execute_tool_calls
from app.tools.registry import get_tool_spec


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_knowledge_tool_is_registered_with_read_only_policy():
    spec = get_tool_spec("query_faq")
    assert spec is not None
    assert spec.permission == "read"
    assert spec.timeout == 30
    assert spec.max_retries == 0
    assert spec.json_schema["required"] == ["keyword"]


@pytest.mark.anyio
async def test_knowledge_tool_converts_existing_retrieval_to_ch03_hits(monkeypatch):
    from app.tools.builtin.knowledge import query_faq

    search = AsyncMock(return_value=[
        {"id": 1, "score": .7, "questions": "运费", "answer": "满99元包邮"},
        {"id": 2, "score": .6, "questions": "运费与包邮", "answer": "未满10元运费"},
    ])
    monkeypatch.setattr(retrieval, "search_knowledge", search)
    result = await query_faq.ainvoke({"keyword": " 邮费是多少？ "})
    assert result == {"hits": [
        {"question": "运费", "answer": "满99元包邮"},
        {"question": "运费与包邮", "answer": "未满10元运费"},
    ]}
    search.assert_awaited_once_with("邮费是多少？")


@pytest.mark.anyio
async def test_no_hit_is_a_successful_tool_result(monkeypatch):
    monkeypatch.setattr(retrieval, "search_knowledge", AsyncMock(return_value=[]))
    run, = await execute_tool_calls([
        {"name": "query_faq", "args": {"keyword": "无关问题"}, "id": "faq", "type": "tool_call"},
    ])
    assert run.ok
    content = json.loads(run.tool_message.content)
    assert content["hits"] == []
    assert content["message"]


@pytest.mark.anyio
async def test_service_failure_is_an_error_and_not_retried(monkeypatch):
    search = AsyncMock(side_effect=ConnectionError("private upstream"))
    monkeypatch.setattr(retrieval, "search_knowledge", search)
    run, = await execute_tool_calls([
        {"name": "query_faq", "args": {"keyword": "邮费"}, "id": "faq", "type": "tool_call"},
    ])
    assert not run.ok
    assert json.loads(run.tool_message.content)["error"]["code"] == "connection_error"
    assert "private" not in run.tool_message.content
    search.assert_awaited_once()


@pytest.mark.anyio
async def test_blank_question_is_rejected_before_search(monkeypatch):
    from app.tools.builtin.knowledge import query_faq

    search = AsyncMock()
    monkeypatch.setattr(retrieval, "search_knowledge", search)
    with pytest.raises(ValidationError):
        await query_faq.ainvoke({"keyword": " "})
    search.assert_not_awaited()


@pytest.mark.anyio
async def test_evidence_order_places_best_at_ends(monkeypatch):
    from app.tools.builtin.knowledge import query_faq
    monkeypatch.setattr(retrieval, "search_knowledge", AsyncMock(return_value=[
        {"questions": str(i), "answer": "正文"} for i in range(1, 6)]))
    result = await query_faq.ainvoke({"keyword": "问题"})
    assert [r["question"] for r in result["hits"]] == ["1", "3", "5", "4", "2"]
