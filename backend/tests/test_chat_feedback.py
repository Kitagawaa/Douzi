import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.common.config import settings
from app.core.llm import get_chat_model
from app.db import conversation_repository, session as database
from app.db.models import Conversation, ConversationSummary, LowConfidenceQuestion, Message, ReviewQueue, ToolAuditLog
from app.knowledge_base import retrieval
from app.services import chat
from main import app
from test_chat import read_events, tool_call


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def feedback_client(monkeypatch, graph_model):
    schema = f"test_feedback_{uuid4().hex}"
    admin = create_async_engine(settings.database_url)
    engine = create_async_engine(
        settings.database_url, connect_args={"server_settings": {"search_path": schema}},
    )
    monkeypatch.setattr(database, "async_session", async_sessionmaker(engine, expire_on_commit=False))
    monkeypatch.setattr(chat, "checkpointer", InMemorySaver(serde=chat.checkpointer.serde))
    app.dependency_overrides[get_chat_model] = lambda: graph_model
    try:
        async with admin.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
            await conn.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            for table in (Conversation, ConversationSummary, Message, ReviewQueue, LowConfidenceQuestion, ToolAuditLog):
                await conn.run_sync(table.__table__.create)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_chat_model, None)
        await asyncio.gather(*list(chat._context_tasks.values()))
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


async def pool_rows():
    async with database.get_session() as session:
        return (await session.scalars(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).all()


@pytest.mark.anyio
async def test_feedback_keeps_first_turn_evidence_across_repeat_and_restart(
    feedback_client, monkeypatch, graph_responses,
):
    hits = [{"id": 11, "questions": "运费", "answer": "第一轮原文", "score": .94}]
    later = [{"id": 12, "questions": "运费", "answer": "第二轮原文", "score": .87}]
    monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(side_effect=[
        retrieval.RetrievalResult(hits, "matched", .94, .15, hits),
        retrieval.RetrievalResult(later, "matched", .87, .15, later),
    ]))
    graph_responses["items"] = [
        {"content": '{"intent":"商品咨询","confidence":0.9}'},
        {"content": '{"useful":true,"reason":"证据明确"}'},
        {"content": "运费见[1]。"},
        {"content": "运费怎么算？"},
        {"content": '{"intent":"商品咨询","confidence":0.9}'},
        {"content": '{"useful":true,"reason":"证据明确"}'},
        {"content": "新的运费见[1]。"},
    ]
    req = {"user_id": "owner", "message": "运费怎么算？"}
    first = read_events((await feedback_client.post("/api/chat", json=req)).text)
    conversation_id = first[0]["conversation_id"]
    second = read_events((await feedback_client.post("/api/chat", json={**req, "conversation_id": conversation_id})).text)
    first_id = first[-1]["message_id"]
    second_id = second[-1]["message_id"]
    assert first_id != second_id

    # 丢弃图内存后，从持久化的答复定位原话和当轮证据。
    monkeypatch.setattr(chat, "checkpointer", InMemorySaver(serde=chat.checkpointer.serde))
    feedback = {"user_id": "owner", "message_id": first_id}
    assert (await feedback_client.post("/api/chat/feedback", json={**feedback, "user_id": "other"})).status_code == 404
    assert (await feedback_client.post("/api/chat/feedback", json={**feedback, "message_id": first_id - 1})).status_code == 404
    responses = await asyncio.gather(*(feedback_client.post("/api/chat/feedback", json=feedback) for _ in range(2)))
    assert [response.status_code for response in responses] == [204, 204]
    row, = await pool_rows()
    assert row.source == "user_feedback"
    assert row.answer_message_id == first_id
    assert row.raw_question == req["message"]
    assert row.top_score == .94 and row.threshold is None
    assert [(item["answer"], item["score"]) for item in row.retrieved_chunks] == [("第一轮原文", .94)]


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["no_search", "no_hit", "faq", "faq_no_hit", "faq_failed"])
async def test_feedback_preserves_snapshot_meaning(feedback_client, monkeypatch, graph_responses, case):
    if case == "no_hit":
        monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(return_value=
            retrieval.RetrievalResult([], "no_hit", None, .15, [])))
        graph_responses["items"] = [{"content": '{"intent":"商品咨询","confidence":0.9}'}]
    elif case.startswith("faq"):
        hits = [{"id": 10, "questions": "付款方式", "answer": "支持银行卡", "score": .77}]
        result = (retrieval.RetrievalResult([], "no_hit", None, .28, []) if case == "faq_no_hit"
                  else retrieval.RetrievalResult(hits, "matched", .77, .28, hits))
        monkeypatch.setattr(retrieval, "search_knowledge_with_expansion", AsyncMock(
            return_value=result, side_effect=ConnectionError if case == "faq_failed" else None,
        ))
        graph_responses["items"] = [
            {"content": '{"intent":"订单","confidence":0.9}'},
            {"tool_calls": [tool_call("query_faq", {"keyword": "付款方式"})]},
            {"content": "支持银行卡。[1]"},
        ]
    else:
        graph_responses["items"] = [{"content": '{"intent":"闲聊","confidence":0.9}'}]
    events = read_events((await feedback_client.post(
        "/api/chat", json={"user_id": "owner", "message": "用户原话"},
    )).text)
    assert events[-1]["event"] == "done"
    response = await feedback_client.post(
        "/api/chat/feedback", json={"user_id": "owner", "message_id": events[-1]["message_id"]},
    )
    assert response.status_code == 204
    row = next(row for row in await pool_rows() if row.source == "user_feedback")
    if case == "faq":
        assert [(item["answer"], item["score"]) for item in row.retrieved_chunks] == [("支持银行卡", .77)]
    else:
        assert row.retrieved_chunks == ([] if case in ("no_hit", "faq_no_hit") else None)


@pytest.mark.anyio
async def test_old_answer_feedback_recovers_original_before_order_selection(feedback_client):
    conversation = await conversation_repository.create_conversation("owner")
    await conversation_repository.add_message(conversation.id, "user", "我想退货")
    await conversation_repository.add_message(conversation.id, "user", "已选择模拟订单 1001：商品。")
    answer = await conversation_repository.add_message(conversation.id, "assistant", "退货答复")
    response = await feedback_client.post("/api/chat/feedback", json={"user_id": "owner", "message_id": answer.id})
    assert response.status_code == 204
    row, = await pool_rows()
    assert row.raw_question == "我想退货"
    assert row.retrieved_chunks is None
    assert "历史回复缺少召回快照" in row.reason


@pytest.mark.anyio
async def test_old_answer_feedback_does_not_cross_previous_reply(feedback_client):
    conversation = await conversation_repository.create_conversation("owner")
    await conversation_repository.add_message(conversation.id, "user", "上一轮问题")
    await conversation_repository.add_message(conversation.id, "assistant", "上一轮答复")
    await conversation_repository.add_message(conversation.id, "user", "确认提交工单。")
    answer = await conversation_repository.add_message(conversation.id, "assistant", "请说明工单详情。")
    response = await feedback_client.post("/api/chat/feedback", json={"user_id": "owner", "message_id": answer.id})
    assert response.status_code == 204
    row, = await pool_rows()
    assert row.raw_question == "确认提交工单。"
