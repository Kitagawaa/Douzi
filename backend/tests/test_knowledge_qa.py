from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import kb
from app.core import embeddings
from app.db import knowledge_repository
from app.knowledge_base import qa, retrieval
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_answer_uses_top_k_and_only_current_saved_chunks(monkeypatch):
    embed = AsyncMock(return_value=[1.0] * 1024)
    monkeypatch.setattr(embeddings, "embed_query", embed)
    searched = []

    def search(vector, top_k):
        searched.append((vector, top_k))
        return [
            {"id": 8, "score": 0.71, "question": "运费怎么算", "answer": "满 99 元包邮。", "category": "配送", "section_path": "配送 / 运费", "content_type": "规则"},
            {"id": 9, "score": 0.65, "question": "旧规则", "answer": "旧内容", "category": "配送", "section_path": "配送 / 运费", "content_type": "规则"},
        ]

    async def saved(ids):
        assert ids == [8, 9]
        return {8: SimpleNamespace(
            id=8, source_file="shipping.md", vectorize_status="done",
            category="配送", section_path="配送 / 运费", questions="运费怎么算",
            answer="满 99 元包邮。",
        )}

    monkeypatch.setattr(retrieval, "_search_hits", search)
    monkeypatch.setattr(knowledge_repository, "get_vectorized_chunks_by_ids", saved, raising=False)
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="满 99 元包邮。")))

    result = await qa.answer_question(" 邮费是多少？ ", 2, model)

    embed.assert_awaited_once_with("邮费是多少？")
    assert searched == [([1.0] * 1024, 2)]
    assert result["answer"] == "满 99 元包邮。"
    assert result["references"] == [{
        "id": 8, "source_file": "shipping.md", "score": 0.71,
        "category": "配送", "section_path": "配送 / 运费", "questions": "运费怎么算",
        "answer": "满 99 元包邮。",
    }]
    prompt = model.ainvoke.call_args.args[0]
    assert "满 99 元包邮" in prompt[1].content
    assert "旧内容" not in prompt[1].content


@pytest.mark.anyio
async def test_no_valid_hits_returns_uncertainty_without_model(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_query", AsyncMock(return_value=[1.0] * 1024))
    monkeypatch.setattr(retrieval, "_search_hits", lambda *_: [])
    model = SimpleNamespace(ainvoke=AsyncMock())
    result = await qa.answer_question("未知商品", 5, model)
    assert "没有找到" in result["answer"]
    assert result["references"] == []
    model.ainvoke.assert_not_awaited()


def test_ask_api_validates_and_returns_references(monkeypatch):
    async def answer(question, top_k, model):
        assert (question, top_k) == ("邮费是多少？", 2)
        return {"answer": "满 99 元包邮。", "references": [{
            "id": 8, "source_file": "shipping.md", "score": 0.71,
            "category": "配送", "section_path": "配送 / 运费", "questions": "运费怎么算",
            "answer": "满 99 元包邮。",
        }]}

    monkeypatch.setattr(kb.qa, "answer_question", answer, raising=False)
    app.dependency_overrides[kb.get_chat_model] = lambda: object()
    try:
        client = TestClient(app)
        response = client.post("/api/kb/ask", json={"question": "邮费是多少？", "top_k": 2})
        assert response.status_code == 200
        assert response.json()["references"][0]["score"] == 0.71
        for payload in ({"question": " ", "top_k": 2}, {"question": "邮费", "top_k": 0}, {"question": "邮费", "top_k": 11}):
            assert client.post("/api/kb/ask", json=payload).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_ask_api_hides_upstream_error(monkeypatch):
    async def fail(*_):
        raise ConnectionError("private Milvus address")

    monkeypatch.setattr(kb.qa, "answer_question", fail, raising=False)
    app.dependency_overrides[kb.get_chat_model] = lambda: object()
    try:
        response = TestClient(app).post("/api/kb/ask", json={"question": "邮费", "top_k": 5})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 502
    assert "private" not in response.text
