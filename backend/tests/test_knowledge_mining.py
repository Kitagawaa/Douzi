from datetime import UTC, datetime
from importlib import import_module
import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import AsyncMock
from uuid import uuid4

from langchain_core.runnables import RunnableLambda
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.db import session as database
from app.db.models import Conversation, KnowledgeChunk, Message, QaExtractionStaging
from app.knowledge_base.documents import chunk_fingerprint


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
async def isolated_database(anyio_backend, monkeypatch):
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            schema = f"test_extraction_{uuid4().hex}"
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            for table in (Conversation.__table__, Message.__table__, KnowledgeChunk.__table__, QaExtractionStaging.__table__):
                await connection.run_sync(table.create)
            monkeypatch.setattr(database, "async_session", async_sessionmaker(
                bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint",
            ))
            try:
                yield
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


class StructuredModel:
    """只替换模型边界，范围查询、批次保存和查重均执行真实实现。"""

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        async def invoke(prompt):
            conversations = [json.loads(line) for line in prompt.messages[-1].content.splitlines()]
            self.calls.append(conversations)
            return self.respond(conversations)
        return RunnableLambda(invoke)


async def seed(count=1, content="满99元包邮。", created_at=None):
    async with database.get_session() as session:
        rows = [Conversation(user_id=f"test-{i}", **({"created_at": created_at} if created_at else {})) for i in range(count)]
        session.add_all(rows)
        await session.flush()
        for row in rows:
            session.add_all([
                Message(conversation_id=row.id, role="user", content="邮费是多少？"),
                Message(conversation_id=row.id, role="assistant", content=content),
            ])
        return [row.id for row in rows]


def pairs(conversations):
    return {"items": [{"conversation_id": c["conversation_id"], "question": f"问题{c['conversation_id']}", "answer": "原文答案"}
                      for c in conversations]}


async def staged():
    async with database.get_session() as session:
        return list(await session.scalars(select(QaExtractionStaging).order_by(QaExtractionStaging.id)))


@pytest.mark.anyio
async def test_empty_range_does_not_call_model_or_write_candidates():
    mining = import_module("app.knowledge_base.mining")
    model = StructuredModel(pairs)
    result = await mining.extract_history(None, None, None, model)
    assert (result["selected"], result["processed"], result["extracted"], result["kept"], result["discarded"]) == (0, 0, 0, 0, 0)
    assert model.calls == []
    assert await staged() == []


@pytest.mark.anyio
async def test_extract_batches_twenty_preserves_sources_and_does_not_write_knowledge():
    mining = import_module("app.knowledge_base.mining")
    ids = await seed(21)
    model = StructuredModel(pairs)
    result = await mining.extract_history(None, None, None, model)
    assert [len(batch) for batch in model.calls] == [20, 1]
    assert (result["selected"], result["processed"], result["extracted"], result["kept"]) == (21, 21, 21, 21)
    rows = await staged()
    assert [r.source_ref for r in rows] == [f"conv:{i}" for i in ids]
    assert {r.batch_no for r in rows} == {result["batch_no"]}
    async with database.get_session() as session:
        assert list(await session.scalars(select(KnowledgeChunk))) == []


@pytest.mark.anyio
async def test_requested_dates_limit_and_dialog_filter_reach_model():
    mining = import_module("app.knowledge_base.mining")
    from datetime import date
    await seed(created_at=datetime(2026, 10, 23, 15, tzinfo=UTC))
    ids = await seed(2, created_at=datetime(2026, 10, 24, 10, tzinfo=UTC))
    async with database.get_session() as session:
        session.add_all([
            Message(conversation_id=ids[0], role="tool", content="不可送入模型的订单原始数据"),
            Message(conversation_id=ids[0], role="assistant", content="工具调用申请", tool_calls=[{"name": "x"}]),
            Message(conversation_id=ids[0], role="user", content="   "),
        ])
    model = StructuredModel(pairs)
    result = await mining.extract_history(date(2026, 10, 24), date(2026, 10, 24), 1, model)
    assert result["selected"] == 1
    assert model.calls == [[{"conversation_id": ids[0], "messages": [
        {"role": "user", "content": "邮费是多少？"}, {"role": "assistant", "content": "满99元包邮。"},
    ]}]]


@pytest.mark.anyio
async def test_long_dialogs_are_skipped_and_character_budget_splits_batches():
    mining = import_module("app.knowledge_base.mining")
    ids = await seed(4, content="中" * 15000)
    async with database.get_session() as session:
        session.add(Message(conversation_id=ids[-1], role="assistant", content="中" * 20001))
        empty = Conversation(user_id="empty")
        session.add(empty)
        await session.flush()
        session.add(Message(conversation_id=empty.id, role="user", content="只有问题"))
        empty_id = empty.id
    model = StructuredModel(pairs)
    result = await mining.extract_history(None, None, None, model)
    assert [len(batch) for batch in model.calls] == [2, 1]
    assert result["skipped_conversations"] == [ids[-1], empty_id]
    assert result["processed"] == 3


@pytest.mark.anyio
async def test_normalization_uses_questions_not_answers_or_historical_staging():
    mining = import_module("app.knowledge_base.mining")
    ids = await seed()
    async with database.get_session() as session:
        session.add(KnowledgeChunk(category="已有", questions="保修多久？", answer="既有答案",
                                   fingerprint=chunk_fingerprint("已有", "保修多久？", "既有答案")))
        for status in ("kept", "rejected", "approved", "extracted"):
            session.add(QaExtractionStaging(batch_no="old", source_ref="conv:999", question="旧待审问题", answer="旧答案", status=status))
    questions = [" HOW_ MUCH? ", "how much", "保修多久", "旧待审问题", "？？？", "邮费是多少", "运费怎么算"]
    model = StructuredModel(lambda _: {"items": [
        {"conversation_id": ids[0], "question": q, "answer": f"不同答案{i}"} for i, q in enumerate(questions)
    ]})
    result = await mining.extract_history(None, None, None, model)
    assert (result["extracted"], result["kept"], result["discarded"]) == (7, 4, 3)
    saved = await staged()
    assert [r.status for r in saved[:4]] == ["kept", "rejected", "approved", "extracted"]
    assert [r.status for r in saved[4:]] == ["kept", "discarded", "discarded", "kept", "discarded", "kept", "kept"]
    assert saved[4].question == "HOW_ MUCH?"  # 比较键不覆盖保存原文。


@pytest.mark.anyio
async def test_duplicate_questions_across_model_batches_share_one_seen_set():
    mining = import_module("app.knowledge_base.mining")
    await seed(21)
    model = StructuredModel(lambda batch: {"items": [{"conversation_id": batch[0]["conversation_id"], "question": "统一问题", "answer": "统一答案"}]})
    result = await mining.extract_history(None, None, None, model)
    assert (result["extracted"], result["kept"], result["discarded"]) == (2, 1, 1)
    # 历史暂存批次不参与下次查重。
    repeated = await mining.extract_history(None, None, None, model)
    assert repeated["batch_no"] != result["batch_no"]
    assert (repeated["kept"], repeated["discarded"]) == (1, 1)


@pytest.mark.anyio
@pytest.mark.parametrize("output", [
    {"items": [{"conversation_id": 99999, "question": "伪造来源", "answer": "答案"}]},
    {"items": [{"conversation_id": 1, "question": "   ", "answer": "答案"}]},
    {"items": "不是数组"},
])
async def test_invalid_first_batch_is_rejected_without_partial_writes(output):
    mining = import_module("app.knowledge_base.mining")
    await seed()
    with pytest.raises(ValueError):
        await mining.extract_history(None, None, None, StructuredModel(lambda _: output))
    assert await staged() == []


@pytest.mark.anyio
async def test_later_model_failure_preserves_extracted_without_running_dedup():
    mining = import_module("app.knowledge_base.mining")
    await seed(21)
    def respond(batch):
        if len(batch) == 1:
            raise ConnectionError("模拟上游失败")
        return pairs(batch)
    result = await mining.extract_history(None, None, None, StructuredModel(respond))
    assert result["warning"]
    assert (result["processed"], result["extracted"], result["kept"], result["discarded"]) == (20, 20, 0, 0)
    assert {r.status for r in await staged()} == {"extracted"}


@pytest.mark.anyio
async def test_empty_model_result_is_success_but_first_service_error_propagates():
    mining = import_module("app.knowledge_base.mining")
    await seed()
    result = await mining.extract_history(None, None, None, StructuredModel(lambda _: {"items": []}))
    assert result["processed"] == 1 and result["extracted"] == 0
    def fail(_):
        raise ConnectionError("上游失败")
    with pytest.raises(ConnectionError):
        await mining.extract_history(None, None, None, StructuredModel(fail))


@pytest.mark.anyio
async def test_failed_staging_write_rolls_back_whole_first_batch(monkeypatch):
    mining = import_module("app.knowledge_base.mining")
    await seed(2)
    original = mining.staging_repository.insert_candidates
    async def fail_after_flush(session, rows):
        await original(session, rows)
        raise RuntimeError("模拟写入后失败")
    monkeypatch.setattr(mining.staging_repository, "insert_candidates", fail_after_flush)
    with pytest.raises(RuntimeError):
        await mining.extract_history(None, None, None, StructuredModel(pairs))
    assert await staged() == []


@pytest.mark.anyio
async def test_failed_dedup_rolls_back_both_status_groups(monkeypatch):
    mining = import_module("app.knowledge_base.mining")
    ids = await seed()
    original = mining.staging_repository.set_candidate_status
    async def fail_second_update(session, candidate_ids, status):
        await original(session, candidate_ids, status)
        if status == "discarded":
            raise RuntimeError("模拟查重更新失败")
    monkeypatch.setattr(mining.staging_repository, "set_candidate_status", fail_second_update)
    model = StructuredModel(lambda _: {"items": [
        {"conversation_id": ids[0], "question": "相同问题？", "answer": "答案A"},
        {"conversation_id": ids[0], "question": "相同问题", "answer": "答案B"},
    ]})
    result = await mining.extract_history(None, None, None, model)
    assert result["warning"]
    assert (result["extracted"], result["kept"], result["discarded"]) == (2, 0, 0)
    assert [row.status for row in await staged()] == ["extracted", "extracted"]


async def seed_candidate(status="kept"):
    async with database.get_session() as session:
        row = QaExtractionStaging(batch_no="review", source_ref="conv:1", question="运费怎么算？", answer="满99元包邮。", status=status)
        session.add(row)
        await session.flush()
        return row.id


def fake_vector_services(monkeypatch):
    from app.core import embeddings
    from app.knowledge_base import vectorization
    writes = []
    monkeypatch.setattr(embeddings, "embed_texts", AsyncMock(side_effect=lambda texts: [[1.0] + [0.0] * 1023 for _ in texts]))
    monkeypatch.setattr(vectorization, "_upsert_batch", lambda rows: writes.extend(rows))
    return writes


@pytest.mark.anyio
async def test_approval_inserts_without_content_dedup_and_vectorizes_only_new_chunk(monkeypatch):
    mining = import_module("app.knowledge_base.mining")
    writes = fake_vector_services(monkeypatch)
    candidate_id = await seed_candidate()
    async with database.get_session() as session:
        old = KnowledgeChunk(category="历史对话", questions="运费怎么算？", answer="满99元包邮。",
                             fingerprint=chunk_fingerprint("历史对话", "运费怎么算？", "满99元包邮。"))
        session.add(old)
        await session.flush()
        old_id = old.id
    result = await mining.approve_candidate(candidate_id)
    assert result == {"imported": 1, "vectorized": 1, "warning": None}
    async with database.get_session() as session:
        rows = list(await session.scalars(select(KnowledgeChunk).order_by(KnowledgeChunk.id)))
        assert len(rows) == 2
        assert rows[0].id == old_id and rows[0].vectorize_status == "pending"
        new = rows[1]
        assert (new.category, new.source_file, new.section_path, new.content_type) == ("历史对话", "历史对话", "mined", "mined")
        assert new.fingerprint == chunk_fingerprint("历史对话", "运费怎么算？", "满99元包邮。")
        assert new.prev_chunk_id is None and new.next_chunk_id is None
        assert new.vectorize_status == "done" and new.vector_id == str(new.id)
        assert (await session.get(QaExtractionStaging, candidate_id)).status == "approved"
    assert [row["id"] for row in writes] == [new.id]


@pytest.mark.anyio
async def test_rejection_preserves_candidate_without_knowledge_or_vectorization(monkeypatch):
    mining = import_module("app.knowledge_base.mining")
    from app.knowledge_base import vectorization
    vectorize = AsyncMock()
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", vectorize)
    candidate_id = await seed_candidate()
    assert await mining.reject_candidate(candidate_id) is None
    async with database.get_session() as session:
        row = await session.get(QaExtractionStaging, candidate_id)
        assert row.status == "rejected" and row.source_ref == "conv:1"
        assert list(await session.scalars(select(KnowledgeChunk))) == []
    vectorize.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("action", ["approve_candidate", "reject_candidate"])
@pytest.mark.parametrize("status", ["extracted", "discarded", "approved", "rejected"])
async def test_only_kept_candidates_can_be_reviewed(action, status):
    mining = import_module("app.knowledge_base.mining")
    candidate_id = await seed_candidate(status)
    with pytest.raises(ValueError):
        await getattr(mining, action)(candidate_id)
    async with database.get_session() as session:
        assert (await session.get(QaExtractionStaging, candidate_id)).status == status
        assert list(await session.scalars(select(KnowledgeChunk))) == []


@pytest.mark.anyio
@pytest.mark.parametrize("action", ["approve_candidate", "reject_candidate"])
async def test_review_reports_missing_candidate(action):
    mining = import_module("app.knowledge_base.mining")
    with pytest.raises(FileNotFoundError):
        await getattr(mining, action)(999)


@pytest.mark.anyio
@pytest.mark.parametrize("fail_stage", ["insert", "status"])
async def test_approval_rolls_back_new_knowledge_and_review_status_together(monkeypatch, fail_stage):
    mining = import_module("app.knowledge_base.mining")
    candidate_id = await seed_candidate()
    repo = mining.knowledge_repository if fail_stage == "insert" else mining.staging_repository
    name = "insert_chunks" if fail_stage == "insert" else "set_candidate_status"
    original = getattr(repo, name)
    async def fail(*args):
        await original(*args)
        raise RuntimeError("模拟写入后失败")
    monkeypatch.setattr(repo, name, fail)
    with pytest.raises(RuntimeError):
        await mining.approve_candidate(candidate_id)
    async with database.get_session() as session:
        assert (await session.get(QaExtractionStaging, candidate_id)).status == "kept"
        assert list(await session.scalars(select(KnowledgeChunk))) == []


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["embedding", "milvus", "mark_done"])
async def test_vector_failure_preserves_approved_pending_and_can_resume(monkeypatch, failure):
    mining = import_module("app.knowledge_base.mining")
    from app.core import embeddings
    from app.knowledge_base import vectorization
    fake_vector_services(monkeypatch)
    candidate_id = await seed_candidate()
    with monkeypatch.context() as patch:
        if failure == "embedding":
            patch.setattr(embeddings, "embed_texts", AsyncMock(side_effect=ConnectionError("Embedding 不可用")))
        elif failure == "milvus":
            def fail(_):
                raise ConnectionError("Milvus 不可用")
            patch.setattr(vectorization, "_upsert_batch", fail)
        else:
            patch.setattr(mining.knowledge_repository, "mark_chunk_vectorized", AsyncMock(side_effect=RuntimeError("回填失败")))
        result = await mining.approve_candidate(candidate_id)
    assert result["imported"] == 1 and result["vectorized"] == 0 and result["warning"]
    async with database.get_session() as session:
        assert (await session.get(QaExtractionStaging, candidate_id)).status == "approved"
        chunk = await session.scalar(select(KnowledgeChunk))
        assert chunk.vectorize_status == "pending"
        chunk_id = chunk.id
    with pytest.raises(ValueError):
        await mining.approve_candidate(candidate_id)
    assert await vectorization.vectorize_pending() == 1
    async with database.get_session() as session:
        assert (await session.get(KnowledgeChunk, chunk_id)).vectorize_status == "done"


@pytest.mark.anyio
@pytest.mark.parametrize("error_type", [SQLAlchemyError, ConnectionRefusedError, TimeoutError])
async def test_approval_reports_unknown_count_when_progress_query_is_unavailable(monkeypatch, error_type):
    mining = import_module("app.knowledge_base.mining")
    from app.knowledge_base import vectorization
    candidate_id = await seed_candidate()
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", AsyncMock(side_effect=ConnectionError()))
    monkeypatch.setattr(mining.knowledge_repository, "count_vectorized_chunks_by_ids", AsyncMock(side_effect=error_type()))
    result = await mining.approve_candidate(candidate_id)
    assert result["imported"] == 1 and result["vectorized"] is None and result["warning"]


@pytest.mark.anyio
@pytest.mark.parametrize("second_action", ["approve_candidate", "reject_candidate"])
async def test_concurrent_reviews_of_same_candidate_apply_only_once(monkeypatch, second_action):
    mining = import_module("app.knowledge_base.mining")
    from app.knowledge_base import vectorization
    engine = create_async_engine(settings.database_url)
    schema = f"test_review_{uuid4().hex}"
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    tasks = []
    @asynccontextmanager
    async def session_scope():
        async with sessions.begin() as session:
            await session.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            yield session
    try:
        async with engine.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            for table in (KnowledgeChunk.__table__, QaExtractionStaging.__table__):
                await connection.run_sync(table.create)
        async with session_scope() as session:
            row = QaExtractionStaging(batch_no="race", question="问题", answer="答案", status="kept")
            session.add(row)
            await session.flush()
            candidate_id = row.id
        monkeypatch.setattr(mining, "get_session", session_scope)
        entered, release = asyncio.Event(), asyncio.Event()
        original = mining.knowledge_repository.insert_chunks
        async def delayed_insert(session, rows):
            entered.set()
            await release.wait()
            return await original(session, rows)
        monkeypatch.setattr(mining.knowledge_repository, "insert_chunks", delayed_insert)
        async def verify_committed(chunk_ids):
            # 模拟外部向量流程：另一连接必须已经能读到审核结果与正式原文。
            async with session_scope() as session:
                assert (await session.get(QaExtractionStaging, candidate_id)).status == "approved"
                assert await session.get(KnowledgeChunk, chunk_ids[0]) is not None
            return 1
        vectorize = AsyncMock(side_effect=verify_committed)
        monkeypatch.setattr(vectorization, "vectorize_chunk_ids", vectorize)
        first = asyncio.create_task(mining.approve_candidate(candidate_id))
        tasks.append(first)
        await asyncio.wait_for(entered.wait(), timeout=3)
        second = asyncio.create_task(getattr(mining, second_action)(candidate_id))
        tasks.append(second)
        await asyncio.sleep(0.05)
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), timeout=3)
        assert results[0] == {"imported": 1, "vectorized": 1, "warning": None}
        assert isinstance(results[1], ValueError)
        async with session_scope() as session:
            assert (await session.get(QaExtractionStaging, candidate_id)).status == "approved"
            assert len(list(await session.scalars(select(KnowledgeChunk)))) == 1
        vectorize.assert_awaited_once()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        async with engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize('status', ['kept', 'approved', 'rejected', 'discarded', 'extracted'])
async def test_candidate_conversation_reads_saved_source_and_dialog_without_changing_state(status):
    mining = import_module('app.knowledge_base.mining')
    ids = await seed(2)
    async with database.get_session() as session:
        row = QaExtractionStaging(batch_no='source-test', source_ref=f'conv:{ids[1]}',
                                  question='运费？', answer='满99元包邮。', status=status)
        session.add(row)
        # 与抽取输入一致，不将工具原始数据、调用申请或空消息显示为客服正文。
        session.add_all([
            Message(conversation_id=ids[1], role='tool', content='工具原始数据'),
            Message(conversation_id=ids[1], role='assistant', content='调用申请', tool_calls=[{'name': 'query_faq'}]),
            Message(conversation_id=ids[1], role='assistant', content='   '),
            Message(conversation_id=ids[1], role='assistant', content='最后一条完整回复'),
        ])
        await session.flush()
        candidate_id = row.id
    result = await mining.get_candidate_conversation(candidate_id)
    assert result['conversation_id'] == ids[1]
    assert [(m.role, m.content) for m in result['messages']] == [
        ('user', '邮费是多少？'), ('assistant', '满99元包邮。'), ('assistant', '最后一条完整回复'),
    ]
    assert [m.id for m in result['messages']] == sorted(m.id for m in result['messages'])
    assert (await staged())[0].status == status
    async with database.get_session() as session:
        assert list(await session.scalars(select(KnowledgeChunk))) == []


@pytest.mark.anyio
@pytest.mark.parametrize('source_ref', [None, 'export:history', 'conv:abc', 'conv:0', 'conv:999'])
async def test_candidate_conversation_reports_unavailable_source(source_ref):
    mining = import_module('app.knowledge_base.mining')
    async with database.get_session() as session:
        row = QaExtractionStaging(batch_no='missing-source', source_ref=source_ref,
                                  question='问题', answer='答案', status='kept')
        session.add(row)
        await session.flush()
        candidate_id = row.id
    with pytest.raises(FileNotFoundError, match='来源会话'):
        await mining.get_candidate_conversation(candidate_id)


@pytest.mark.anyio
async def test_candidate_conversation_reports_missing_candidate():
    mining = import_module('app.knowledge_base.mining')
    with pytest.raises(FileNotFoundError, match='候选问答不存在'):
        await mining.get_candidate_conversation(999)


@pytest.mark.anyio
async def test_existing_source_conversation_without_messages_returns_empty_list():
    mining = import_module('app.knowledge_base.mining')
    async with database.get_session() as session:
        conversation = Conversation(user_id='empty-dialog')
        session.add(conversation)
        await session.flush()
        row = QaExtractionStaging(batch_no='empty', source_ref=f'conv:{conversation.id}',
                                  question='问题', answer='答案', status='kept')
        session.add(row)
        await session.flush()
        candidate_id, conversation_id = row.id, conversation.id
    assert await mining.get_candidate_conversation(candidate_id) == {'conversation_id': conversation_id, 'messages': []}


@pytest.mark.anyio
async def test_approved_history_reuses_source_queries_and_chunk_and_source_deletion(monkeypatch):
    from app.db import knowledge_repository
    from app.knowledge_base import management, mining

    writes = fake_vector_services(monkeypatch)
    first = await seed_candidate()
    second = await seed_candidate()
    async with database.get_session() as session:
        (await session.get(QaExtractionStaging, second)).question = "付款后多久发货？"
    await mining.approve_candidate(first)
    await mining.approve_candidate(second)
    sources = await knowledge_repository.list_knowledge_files()
    assert len(sources) == 1
    assert sources[0]["source_file"] == "历史对话"
    assert sources[0]["content_type"] == "mined" and sources[0]["chunks"] == 2
    chunks = await knowledge_repository.list_file_chunks("历史对话")
    assert [row.questions for row in chunks] == ["运费怎么算？", "付款后多久发货？"]

    deleted_vectors = []
    monkeypatch.setattr(management, "_delete_vector", lambda chunk_id: deleted_vectors.append(chunk_id))
    monkeypatch.setattr(management, "_delete_vectors", lambda ids: deleted_vectors.extend(ids))
    await management.delete_knowledge_chunk("历史对话", chunks[0].id)
    remaining = await knowledge_repository.list_file_chunks("历史对话")
    assert [row.id for row in remaining] == [chunks[1].id]
    await management.delete_knowledge_file("历史对话")
    assert await knowledge_repository.list_knowledge_files() == []
    assert deleted_vectors == [row["id"] for row in writes]
    assert [row.status for row in await staged()] == ["approved", "approved"]


@pytest.mark.anyio
async def test_duplicate_history_approval_returns_conflict_and_preserves_candidate(monkeypatch):
    from fastapi import HTTPException
    from app.api.mining import approve_candidate

    writes = fake_vector_services(monkeypatch)
    first = await seed_candidate()
    duplicate = await seed_candidate()
    await approve_candidate(first)
    with pytest.raises(HTTPException) as caught:
        await approve_candidate(duplicate)
    assert caught.value.status_code == 409
    assert caught.value.detail == "相同知识已存在，无需重复采纳。"
    async with database.get_session() as session:
        chunks = list(await session.scalars(select(KnowledgeChunk)))
        assert len(chunks) == 1 and chunks[0].vectorize_status == "done"
        assert (await session.get(QaExtractionStaging, duplicate)).status == "kept"
    assert len(writes) == 1
