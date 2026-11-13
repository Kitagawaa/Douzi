import asyncio
import json
from importlib import import_module
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.db import low_confidence_repository, session as database


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def review_db(monkeypatch, anyio_backend):
    schema = f"test_review_{uuid4().hex}"
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(
        settings.database_url, connect_args={"server_settings": {"search_path": schema}},
    )
    monkeypatch.setattr(database, "async_session", async_sessionmaker(engine, expire_on_commit=False))

    def migrate(connection):
        with Operations.context(MigrationContext.configure(connection)):
            for revision in (
                "0006_create_low_confidence_questions", "0010_add_answer_feedback", "0011_create_review_queue",
            ):
                import_module(f"migrations.versions.{revision}").upgrade()

    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.execute(text("CREATE TABLE conversations (id BIGINT PRIMARY KEY)"))
            await connection.execute(text("CREATE TABLE messages (id BIGINT PRIMARY KEY)"))
            await connection.run_sync(migrate)
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


async def add(question, source="retrieval_low_conf", chunks=None):
    await low_confidence_repository.add_question(
        conversation_id=None, raw_question=question, reason="证据不足",
        top_score=None, threshold=None, retrieved_chunks=chunks, source=source,
    )


async def read_rows(engine, table):
    async with engine.connect() as connection:
        return (await connection.execute(text(f"SELECT * FROM {table} ORDER BY id"))).mappings().all()


def decision(question="是否可以额外购买延保？", matched=None):
    return {"content": json.dumps({
        "normalized_question": question, "matched_question_id": matched,
        "ai_suggested_answer": "能否购买延保需核实商品对应的售后规则。",
    }, ensure_ascii=False)}


@pytest.mark.anyio
async def test_batch_merges_two_originals_and_reruns_without_recounting(review_db, graph_model, graph_responses):
    from scripts.process_review_queue import process_pending

    snapshot = [{"chunk_id": 5, "answer": "商品保修期限为一年", "score": .13}]
    await add("保修还能花钱续吗？", chunks=snapshot)
    await add("可以额外购买延保吗？", source="user_feedback")
    graph_responses["items"] = [decision(), decision(matched=1)]

    assert await process_pending(graph_model) == {"created": 1, "merged": 1, "skipped": 0}
    assert await process_pending(graph_model) == {"created": 0, "merged": 0, "skipped": 0}
    first, second = graph_responses["requests"]
    assert first["stream"] is second["stream"] is False
    assert "1" in second["messages"][-1]["content"] and "是否可以额外购买延保？" in second["messages"][-1]["content"]

    review, = await read_rows(review_db, "review_queue")
    assert review["normalized_question"] == "是否可以额外购买延保？"
    assert review["ai_suggested_answer"] and review["review_status"] == "待审"
    assert review["occurrence_count"] == 2 and review["approved_answer"] is None
    raw = await read_rows(review_db, "low_confidence_questions")
    assert [(row["matched_review_id"], row["source"], row["retrieved_chunks"]) for row in raw] == [
        (review["id"], "retrieval_low_conf", snapshot), (review["id"], "user_feedback", None),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["通过", "驳回"])
async def test_match_counts_reviewed_item_without_changing_its_content(review_db, graph_model, graph_responses, status):
    from scripts.process_review_queue import process_pending

    async with review_db.begin() as connection:
        await connection.execute(text("""
            INSERT INTO review_queue (normalized_question, ai_suggested_answer, review_status, approved_answer)
            VALUES ('是否可以额外购买延保？', '原示例', :status, '核准答案')
        """), {"status": status})
    await add("延保怎么买")
    graph_responses["items"] = [decision(matched=1)]
    assert await process_pending(graph_model) == {"created": 0, "merged": 1, "skipped": 0}
    review, = await read_rows(review_db, "review_queue")
    assert review["occurrence_count"] == 2
    assert (review["review_status"], review["approved_answer"], review["ai_suggested_answer"]) == (
        status, "核准答案", "原示例",
    )


@pytest.mark.anyio
@pytest.mark.parametrize("bad_response", [decision(matched=999), decision("延保\x00能买？")])
async def test_bad_model_output_is_left_for_retry_and_other_rows_continue(
    review_db, graph_model, graph_responses, bad_response,
):
    from scripts.process_review_queue import process_pending

    await add("保修还能花钱续吗？")
    await add("可以额外购买延保吗？")
    graph_responses["items"] = [bad_response, decision()]
    assert await process_pending(graph_model) == {"created": 1, "merged": 0, "skipped": 1}
    first, second = await read_rows(review_db, "low_confidence_questions")
    assert first["matched_review_id"] is None and second["matched_review_id"] == 1
    graph_responses["items"] = [decision(matched=1)]
    assert await process_pending(graph_model) == {"created": 0, "merged": 1, "skipped": 0}


@pytest.mark.anyio
async def test_concurrent_batches_count_each_original_once(review_db, graph_model, graph_responses):
    from scripts.process_review_queue import process_pending

    await add("保修还能花钱续吗？")
    await add("可以额外购买延保吗？")
    graph_responses["items"] = [decision(), decision(matched=1)]
    first, second = await asyncio.gather(process_pending(graph_model), process_pending(graph_model))
    assert first["created"] + second["created"] == first["merged"] + second["merged"] == 1
    assert len(graph_responses["requests"]) == 2
    review, = await read_rows(review_db, "review_queue")
    assert review["occurrence_count"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize("matched", [None, 1])
async def test_failure_to_link_rolls_back_new_item_or_counter(review_db, graph_model, graph_responses, matched):
    from scripts.process_review_queue import process_pending

    async with review_db.begin() as connection:
        if matched is not None:
            await connection.execute(text("INSERT INTO review_queue (normalized_question) VALUES ('延保怎么买？')"))
        await connection.execute(text("ALTER TABLE low_confidence_questions ADD CHECK (matched_review_id IS NULL)"))
    await add("可以额外购买延保吗？")
    graph_responses["items"] = [decision(matched=matched)]

    with pytest.raises(IntegrityError):
        await process_pending(graph_model)
    rows = await read_rows(review_db, "review_queue")
    assert [row["occurrence_count"] for row in rows] == ([] if matched is None else [1])
    raw, = await read_rows(review_db, "low_confidence_questions")
    assert raw["matched_review_id"] is None


@pytest.fixture
async def review_client(review_db):
    import httpx
    from app.db.models import KnowledgeChunk
    from main import app

    async with review_db.begin() as connection:
        await connection.run_sync(KnowledgeChunk.__table__.create)
        await connection.execute(text("""
            INSERT INTO review_queue (normalized_question, ai_suggested_answer, occurrence_count)
            VALUES ('延保规则？', '需核实', 2), ('物流规则？', NULL, 3)
        """))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_review_page_processes_pending_questions(review_client, graph_model, graph_responses):
    from app.core.llm import get_chat_model
    from main import app

    await add("保修还能花钱续吗？", source="user_feedback")
    await add("可以额外购买延保吗？")
    await add("这个商品可以分期吗？")
    graph_responses["items"] = [decision(), decision(matched=3), decision(matched=999)]

    app.dependency_overrides[get_chat_model] = lambda: graph_model
    try:
        response = await review_client.get("/api/kb/reviews/pending-count")
        assert response.status_code == 200 and response.json() == {"pending": 3}
        assert not graph_responses["requests"]

        response = await review_client.post("/api/kb/reviews/process")
        assert response.status_code == 200
        assert response.json() == {"created": 1, "merged": 1, "skipped": 1}
        assert (await review_client.get("/api/kb/reviews/pending-count")).json() == {"pending": 1}

        item = (await review_client.get("/api/kb/reviews/3")).json()
        assert item["occurrence_count"] == 2
        assert item["review_status"] == "待审"
        assert [original["raw_question"] for original in item["originals"]] == [
            "保修还能花钱续吗？", "可以额外购买延保吗？",
        ]
    finally:
        del app.dependency_overrides[get_chat_model]


@pytest.mark.anyio
async def test_review_page_can_continue_past_a_failed_batch(review_client, graph_model, graph_responses, monkeypatch):
    from app.core.llm import get_chat_model
    from main import app

    for index in range(11):
        await add(f"待整理问题 {index}")
    graph_responses["items"] = [decision(matched=999)] * 10 + [decision()]
    monkeypatch.setitem(app.dependency_overrides, get_chat_model, lambda: graph_model)

    first = await review_client.post("/api/kb/reviews/process")
    assert first.json() == {"created": 0, "merged": 0, "skipped": 10}
    second = await review_client.post("/api/kb/reviews/process?offset=10")
    assert second.json() == {"created": 1, "merged": 0, "skipped": 0}
    assert (await review_client.get("/api/kb/reviews/pending-count")).json() == {"pending": 10}


@pytest.mark.anyio
async def test_review_lists_and_opens_linked_evidence(review_db, review_client):
    snapshot = [{"question": "保修多久？", "answer": "一年", "score": .12}]
    await add("能付费延保吗？", source="user_feedback", chunks=snapshot)
    async with review_db.begin() as connection:
        await connection.execute(text("UPDATE low_confidence_questions SET matched_review_id = 1"))

    response = await review_client.get("/api/kb/reviews")
    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == [2, 1]
    detail = (await review_client.get("/api/kb/reviews/1")).json()
    assert detail["ai_suggested_answer"] == "需核实"
    original, = detail["originals"]
    assert (original["raw_question"], original["source"], original["retrieved_chunks"]) == (
        "能付费延保吗？", "user_feedback", snapshot,
    )
    assert (await review_client.get("/api/kb/reviews/99")).status_code == 404
    assert (await review_client.get("/api/kb/reviews/9223372036854775808")).status_code == 422


@pytest.mark.anyio
async def test_review_commits_confirmed_answer_then_vectorizes_once(review_db, review_client, monkeypatch):
    from app.knowledge_base import vectorization

    async def vectorize(ids):
        knowledge, = await read_rows(review_db, "knowledge_chunks")
        assert ids == [knowledge["id"]]
        assert knowledge["answer"] == "仅部分商品支持。"
        assert (await read_rows(review_db, "review_queue"))[0]["review_status"] == "通过"
        return 1

    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", vectorize)
    assert (await review_client.post("/api/kb/reviews/1/approve", json={"answer": "  "})).status_code == 422
    responses = await asyncio.gather(*(
        review_client.post("/api/kb/reviews/1/approve", json={"answer": " 仅部分商品支持。 "})
        for _ in range(2)
    ))
    assert sorted(response.status_code for response in responses) == [200, 409]
    approved = next(response.json() for response in responses if response.status_code == 200)
    assert approved["vectorized"] == 1
    assert (await read_rows(review_db, "review_queue"))[0]["approved_answer"] == "仅部分商品支持。"


@pytest.mark.anyio
async def test_review_reject_and_keep_pending_on_vector_failure(review_db, review_client, monkeypatch):
    from app.knowledge_base import vectorization

    async def vectorize(_):
        raise TimeoutError

    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", vectorize)
    assert (await review_client.post("/api/kb/reviews/2/reject")).status_code == 204
    assert not await read_rows(review_db, "knowledge_chunks")
    assert (await review_client.post("/api/kb/reviews/2/approve", json={"answer": "规则"})).status_code == 409
    response = await review_client.post("/api/kb/reviews/1/approve", json={"answer": "可以申请延保。"})
    assert response.status_code == 200 and response.json()["warning"]
    knowledge, = await read_rows(review_db, "knowledge_chunks")
    assert knowledge["vectorize_status"] == "pending"
    assert [row["review_status"] for row in await read_rows(review_db, "review_queue")] == ["通过", "驳回"]
