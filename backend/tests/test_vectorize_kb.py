import pytest
from types import SimpleNamespace

from scripts import vectorize_kb


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_cli_reports_completed_and_remaining_and_closes_clients(monkeypatch, capsys):
    closed = []

    async def vectorize_pending():
        return 51

    async def count_pending():
        return 0

    async def close_embedding():
        closed.append("embedding")

    async def close_database():
        closed.append("database")

    monkeypatch.setattr(vectorize_kb.vectorization, "vectorize_pending", vectorize_pending)
    monkeypatch.setattr(vectorize_kb.knowledge_repository, "count_pending_chunks", count_pending)
    monkeypatch.setattr(vectorize_kb.embeddings, "close_client", close_embedding)
    monkeypatch.setattr(vectorize_kb, "engine", SimpleNamespace(dispose=close_database))

    await vectorize_kb.main()

    assert "51" in capsys.readouterr().out
    assert closed == ["embedding", "database"]
