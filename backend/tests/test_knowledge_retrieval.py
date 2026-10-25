from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.api import kb
from app.core import embeddings
from app.db import knowledge_repository
from app.knowledge_base import retrieval
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_search_preserves_rank_and_filters_stale_chunks(monkeypatch):
    embed = AsyncMock(return_value=[0.1] * 1024)
    monkeypatch.setattr(embeddings, "embed_query", embed)
    monkeypatch.setattr(retrieval, "_search_hits", lambda vector, top_k: [
        {"id": 2, "score": 0.82}, {"id": 3, "score": 0.75}, {"id": 1, "score": 0.71},
    ])
    get_saved = AsyncMock(return_value={
        2: SimpleNamespace(source_file="a.md", category="配送", section_path=None, questions="邮费", answer="满 99 包邮"),
        1: SimpleNamespace(source_file="b.md", category="售后", section_path="退货", questions="退货", answer="7 天内"),
    })
    monkeypatch.setattr(knowledge_repository, "get_vectorized_chunks_by_ids", get_saved)

    result = await retrieval.search_knowledge(" 邮费是多少？ ", 3)

    embed.assert_awaited_once_with("邮费是多少？")
    get_saved.assert_awaited_once_with([2, 3, 1])
    assert [(item["id"], item["score"]) for item in result] == [(2, 0.82), (1, 0.71)]
    assert result[0]["section_path"] == ""
    assert result[0]["answer"] == "满 99 包邮"


def test_search_api_validates_and_returns_references(monkeypatch):
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(kb.retrieval, "search_knowledge", search)
    client = TestClient(app)
    response = client.post("/api/kb/search", json={"question": " 邮费 ", "top_k": 2})
    assert response.status_code == 200
    assert response.json() == {"references": []}
    search.assert_awaited_once_with("邮费", 2)
    for payload in ({"question": " "}, {"question": "邮费", "top_k": 0}, {"question": "邮费", "top_k": 11}):
        assert client.post("/api/kb/search", json=payload).status_code == 422


def test_search_api_hides_upstream_error(monkeypatch):
    monkeypatch.setattr(kb.retrieval, "search_knowledge", AsyncMock(side_effect=ConnectionError("private Milvus address")))
    response = TestClient(app).post("/api/kb/search", json={"question": "邮费"})
    assert response.status_code == 502
    assert "private" not in response.text


def test_standalone_knowledge_answer_endpoint_is_removed():
    client = TestClient(app)
    assert "/api/kb/ask" not in client.get("/openapi.json").json()["paths"]
    assert client.post("/api/kb/ask", json={"question": "邮费是多少？"}).status_code == 404


@pytest.mark.anyio
async def test_min_score_filters_before_reading_body_and_keeps_boundary(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_query", AsyncMock(return_value=[0.1] * 1024))
    monkeypatch.setattr(retrieval, "_search_hits", lambda *_: [
        {"id": 1, "score": 0.8}, {"id": 2, "score": 0.6}, {"id": 3, "score": 0.59},
    ])
    saved = AsyncMock(return_value={i: SimpleNamespace(
        source_file="a.md", category="配送", section_path="运费", questions="邮费", answer="规则",
    ) for i in (1, 2)})
    monkeypatch.setattr(knowledge_repository, "get_vectorized_chunks_by_ids", saved)
    result = await retrieval.search_knowledge("邮费", 3, min_score=0.6)
    assert [row["id"] for row in result] == [1, 2]
    saved.assert_awaited_once_with([1, 2])


@pytest.mark.anyio
async def test_all_low_scores_skip_database_read(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_query", AsyncMock(return_value=[0.1] * 1024))
    monkeypatch.setattr(retrieval, "_search_hits", lambda *_: [{"id": 1, "score": 0.2}])
    monkeypatch.setattr(retrieval.settings, "retrieval_min_score", 0.6)
    saved = AsyncMock()
    monkeypatch.setattr(knowledge_repository, "get_vectorized_chunks_by_ids", saved)
    result = await retrieval.search_knowledge("无关问题", 5)
    assert result == []
    saved.assert_not_awaited()
