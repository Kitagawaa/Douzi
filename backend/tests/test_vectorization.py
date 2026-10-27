from types import SimpleNamespace

import pytest

from app.knowledge_base import vectorization


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_rows(count):
    return [SimpleNamespace(
        id=index, category="政策", questions=f"问题{index}", answer=f"回答{index}",
        section_path=f"政策 / 问题{index}", content_type="policy", vectorize_status="pending",
    ) for index in range(1, count + 1)]


@pytest.mark.anyio
async def test_vectorize_chunk_ids_does_not_process_unrelated_pending_rows(monkeypatch):
    rows = make_rows(3)
    upserted = []

    async def list_selected(ids):
        return [row for row in rows if row.id in ids and row.vectorize_status == "pending"]

    async def embed_texts(texts):
        return [[0.1] * 1024 for _ in texts]

    async def mark_done(chunk_id):
        rows[chunk_id - 1].vectorize_status = "done"

    monkeypatch.setattr(vectorization.knowledge_repository, "list_pending_chunks_by_ids", list_selected, raising=False)
    monkeypatch.setattr(vectorization.knowledge_repository, "mark_chunk_vectorized", mark_done)
    monkeypatch.setattr(vectorization.embeddings, "embed_texts", embed_texts)
    monkeypatch.setattr(vectorization, "_upsert_batch", lambda batch: upserted.extend(item["id"] for item in batch))

    assert await vectorization.vectorize_chunk_ids([1, 3]) == 2
    assert upserted == [1, 3]
    assert [row.vectorize_status for row in rows] == ["done", "pending", "done"]


@pytest.mark.anyio
async def test_vectorization_reads_next_batch_until_pending_is_empty(monkeypatch):
    rows = make_rows(205)
    upserted = []
    embedded = []

    async def list_pending(limit):
        assert limit == 100
        return [row for row in rows if row.vectorize_status == "pending"][:limit]

    async def embed_texts(texts):
        embedded.extend(texts)
        return [[0.1] * 1024 for _ in texts]

    def upsert(batch):
        upserted.append([item["id"] for item in batch])

    async def mark_done(chunk_id):
        rows[chunk_id - 1].vectorize_status = "done"

    monkeypatch.setattr(vectorization.knowledge_repository, "list_pending_chunks", list_pending)
    monkeypatch.setattr(vectorization.knowledge_repository, "mark_chunk_vectorized", mark_done)
    monkeypatch.setattr(vectorization.embeddings, "embed_texts", embed_texts)
    monkeypatch.setattr(vectorization, "_upsert_batch", upsert)

    assert await vectorization.vectorize_pending() == 205
    assert [len(batch) for batch in upserted] == [100, 100, 5]
    assert embedded[0] == "政策\n问题1\n回答1"
    assert all(row.vectorize_status == "done" for row in rows)


@pytest.mark.anyio
async def test_vectorization_stops_on_mark_failure_and_rerun_upserts_pending(monkeypatch):
    rows = make_rows(3)
    upserted = []
    failed_once = False

    async def list_pending(limit):
        return [row for row in rows if row.vectorize_status == "pending"][:limit]

    async def embed_texts(texts):
        return [[0.1] * 1024 for _ in texts]

    def upsert(batch):
        upserted.append([item["id"] for item in batch])

    async def mark_done(chunk_id):
        nonlocal failed_once
        if chunk_id == 2 and not failed_once:
            failed_once = True
            raise RuntimeError("回填失败")
        rows[chunk_id - 1].vectorize_status = "done"

    monkeypatch.setattr(vectorization.knowledge_repository, "list_pending_chunks", list_pending)
    monkeypatch.setattr(vectorization.knowledge_repository, "mark_chunk_vectorized", mark_done)
    monkeypatch.setattr(vectorization.embeddings, "embed_texts", embed_texts)
    monkeypatch.setattr(vectorization, "_upsert_batch", upsert)

    with pytest.raises(RuntimeError, match="回填失败"):
        await vectorization.vectorize_pending()
    assert [row.vectorize_status for row in rows] == ["done", "pending", "pending"]

    assert await vectorization.vectorize_pending() == 2
    assert upserted == [[1, 2, 3], [2, 3]]


@pytest.mark.anyio
async def test_oversized_combined_text_fails_before_embedding(monkeypatch):
    from unittest.mock import AsyncMock, Mock
    rows = make_rows(1)
    rows[0].answer = "中" * 21845
    embed = AsyncMock()
    upsert = Mock()
    mark = AsyncMock()
    monkeypatch.setattr(vectorization.embeddings, "embed_texts", embed)
    monkeypatch.setattr(vectorization, "_upsert_batch", upsert)
    monkeypatch.setattr(vectorization.knowledge_repository, "mark_chunk_vectorized", mark)
    with pytest.raises(ValueError, match="text"):
        await vectorization._vectorize_batch(rows)
    embed.assert_not_called()
    upsert.assert_not_called()
    mark.assert_not_called()
