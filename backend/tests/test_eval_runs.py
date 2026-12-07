import asyncio
from datetime import datetime
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.db import session as database


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def eval_db(monkeypatch, anyio_backend):
    schema = f"test_eval_{uuid4().hex}"
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(
        settings.database_url, connect_args={"server_settings": {"search_path": schema}},
    )
    monkeypatch.setattr(database, "async_session", async_sessionmaker(engine, expire_on_commit=False))
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


def migrate(connection, action):
    with Operations.context(MigrationContext.configure(connection)):
        migration = import_module("migrations.versions.0012_create_eval_runs")
        getattr(migration, action)()


SAMPLE = dict(
    case_id="policy-001", question="能退货吗？", should_refuse=False,
    reference_sections=[["退货"]], answer_points=["支持退货"],
)
UNANSWERABLE = dict(case_id="unanswerable-001", question="能查询天气吗？", should_refuse=True)


@pytest.mark.anyio
async def test_page_starts_one_evaluation_and_can_retry(monkeypatch):
    import sys
    from app.api import kb
    from main import app

    first = SimpleNamespace(returncode=None)
    second = SimpleNamespace(returncode=None)
    start = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    monkeypatch.setattr(kb, "_evaluation_process", None, raising=False)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        url = "/api/kb/eval-runs"
        assert (await client.get(f"{url}/status")).json() == {"status": "idle"}
        starts = await asyncio.gather(client.post(url), client.post(url))
        assert sorted(response.status_code for response in starts) == [202, 409]
        assert next(response for response in starts if response.status_code == 202).json() == {"status": "running"}
        start.assert_awaited_once()
        assert start.await_args.args == (sys.executable, "-m", "scripts.run_evaluation", "--triggered-by", "手动")
        assert start.await_args.kwargs["cwd"].name == "backend"
        assert (await client.get(f"{url}/status")).json() == {"status": "running"}

        first.returncode = 1
        assert (await client.get(f"{url}/status")).json() == {"status": "failed"}
        assert (await client.post(url)).status_code == 202
        second.returncode = 0
        assert (await client.get(f"{url}/status")).json() == {"status": "completed"}


@pytest.mark.anyio
async def test_two_rounds_use_fresh_evidence_and_api_returns_time_order(eval_db, monkeypatch):
    from main import app
    from scripts import run_evaluation as evaluation

    async with eval_db.begin() as connection:
        await connection.run_sync(migrate, "upgrade")

    original = dict(id=1, questions="退货", answer="支持退货", section_path="退货", score=.1)
    empty = SimpleNamespace(hits=[], retrieved_chunks=[])
    search = AsyncMock(side_effect=[
        TimeoutError, SimpleNamespace(hits=[], retrieved_chunks=[original]), empty,
        empty, empty,
    ])
    monkeypatch.setattr(evaluation.retrieval, "search_knowledge_result", search)
    scorer = SimpleNamespace(
        generate_answer=AsyncMock(side_effect=["支持退货", "未找到相关信息"]),
        judge_faithfulness=AsyncMock(side_effect=[
            SimpleNamespace(faithful=True), SimpleNamespace(faithful=False),
        ]),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        url = "/api/kb/eval-runs"
        assert (await client.get(url)).json() == []
        await evaluation.run_round([SAMPLE, UNANSWERABLE], scorer, "手动", concurrency=1)
        await evaluation.run_round([SAMPLE, UNANSWERABLE], scorer, "定时", concurrency=1)
        async with eval_db.begin() as connection:
            await connection.execute(text("""
                UPDATE eval_runs SET created_at = CASE id
                    WHEN 1 THEN '2026-11-12 04:00:00+00'::timestamptz
                    ELSE '2026-11-11 04:00:00+00'::timestamptz END
            """))
        response = await client.get(url)
        assert response.status_code == 200

    assert [call.args[0] for call in search.await_args_list] == [
        SAMPLE["question"], SAMPLE["question"], UNANSWERABLE["question"],
        SAMPLE["question"], UNANSWERABLE["question"],
    ]
    first, second = response.json()
    assert (first["triggered_by"], second["triggered_by"]) == ("定时", "手动")
    assert first["dataset_size"] == second["dataset_size"] == 2
    assert scorer.generate_answer.await_count == scorer.judge_faithfulness.await_count == 2
    assert datetime.fromisoformat(first["created_at"]).tzinfo is not None
    assert first["metrics"] == dict.fromkeys(("recall_at_5", "recall_at_10", "mrr", "faithfulness"), 0)
    assert second["metrics"] == dict.fromkeys(first["metrics"], 1)
    for generated, judged in zip(scorer.generate_answer.await_args_list, scorer.judge_faithfulness.await_args_list):
        assert generated.args[1] is judged.args[1]
    assert scorer.generate_answer.await_args_list[0].args[1][0]["answer"] == original["answer"]

    async with eval_db.begin() as connection:
        await connection.run_sync(migrate, "downgrade")
        assert await connection.scalar(text("SELECT to_regclass('eval_runs')")) is None


@pytest.mark.anyio
async def test_failed_sample_keeps_round_out_of_history(monkeypatch):
    from scripts import run_evaluation as evaluation

    async def retrieve(*args, **kwargs):
        await asyncio.sleep(0)
        return SimpleNamespace(hits=[], retrieved_chunks=[])

    search = AsyncMock(side_effect=retrieve)
    monkeypatch.setattr(evaluation.retrieval, "search_knowledge_result", search)
    save = AsyncMock()
    monkeypatch.setattr(evaluation, "get_session", save)
    scorer = SimpleNamespace(
        generate_answer=AsyncMock(return_value="没有足够证据"),
        judge_faithfulness=AsyncMock(side_effect=TimeoutError),
    )
    samples = [{**SAMPLE, "case_id": f"policy-{i:03}"} for i in range(1, 10)]
    with pytest.raises(RuntimeError, match="policy-001 忠实度 .*TimeoutError"):
        await evaluation.run_round(samples, scorer, "定时", concurrency=1)
    assert search.await_count < len(samples)
    save.assert_not_called()
