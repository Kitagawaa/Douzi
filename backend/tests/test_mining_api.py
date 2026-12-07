"""HTTP 契约测试；抽取和审核事务另由业务集成测试覆盖。"""

from contextlib import asynccontextmanager
from datetime import date, datetime, UTC
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError, OperationalError

from app.core.llm import get_chat_model
from app.db import staging_repository
from app.db.models import QaExtractionStaging
from app.knowledge_base import mining
from main import app


@pytest.fixture
def client():
    # 不构建真实模型，不请求外部服务。
    model = object()
    app.dependency_overrides[get_chat_model] = lambda: model
    try:
        with TestClient(app) as client:
            yield client, model
    finally:
        app.dependency_overrides.pop(get_chat_model, None)


def extraction_result(**overrides):
    return {"batch_no": "mine-test", "selected": 0, "processed": 0,
            "skipped_conversations": [], "extracted": 0, "kept": 0,
            "discarded": 0, "warning": None, **overrides}


@pytest.mark.parametrize("payload,dates", [
    ({}, (None, None, None)),
    ({"limit": 10_000}, (None, None, 10_000)),
    ({"start_date": "2026-10-01", "end_date": "2026-10-25", "limit": 5},
     (date(2026, 10, 1), date(2026, 10, 25), 5)),
])
def test_extract_accepts_optional_range_and_returns_empty_result(client, monkeypatch, payload, dates):
    http, model = client
    extract = AsyncMock(return_value=extraction_result())
    monkeypatch.setattr(mining, "extract_history", extract)
    response = http.post("/api/kb/mining/extract", json=payload)
    assert response.status_code == 200
    assert response.json() == extraction_result()
    extract.assert_awaited_once_with(*dates, model)


@pytest.mark.parametrize("payload", [
    {"limit": 0}, {"limit": 10_001}, {"start_date": "bad"},
    {"start_date": "2026-10-25", "end_date": "2026-10-01"}, {"end_date": "9999-12-31"},
])
def test_extract_rejects_invalid_range_before_calling_model(client, monkeypatch, payload):
    extract = AsyncMock()
    monkeypatch.setattr(mining, "extract_history", extract)
    assert client[0].post("/api/kb/mining/extract", json=payload).status_code == 422
    extract.assert_not_awaited()


def test_extract_preserves_partial_progress_and_warning(client, monkeypatch):
    result = extraction_result(selected=40, processed=20, extracted=2, warning="部分抽取失败。")
    monkeypatch.setattr(mining, "extract_history", AsyncMock(return_value=result))
    response = client[0].post("/api/kb/mining/extract", json={})
    assert response.status_code == 200
    assert response.json() == result


@pytest.mark.parametrize("error,status", [
    (RuntimeError("private model error"), 502),
    (ValueError("private invalid model output"), 502),
    (OperationalError("query", {}, Exception("private database error")), 503),
])
def test_extract_reports_failure_without_leaking_details(client, monkeypatch, error, status):
    monkeypatch.setattr(mining, "extract_history", AsyncMock(side_effect=error))
    response = client[0].post("/api/kb/mining/extract", json={})
    assert response.status_code == status
    assert "private" not in response.text


@pytest.mark.parametrize("params,expected", [
    ({}, {"status": None, "batch_no": None, "offset": 0, "limit": 20}),
    ({"status": "approved", "batch_no": "mine-test", "offset": 20, "limit": 100},
     {"status": "approved", "batch_no": "mine-test", "offset": 20, "limit": 100}),
])
def test_staging_returns_saved_fields_with_pagination(client, monkeypatch, params, expected):
    session = object()
    @asynccontextmanager
    async def get_session():
        yield session
    monkeypatch.setattr(mining, "get_session", get_session)
    rows = AsyncMock(return_value={"total": 21, "items": [QaExtractionStaging(
        id=9, batch_no="mine-test", source_ref="conv:3", question="邮费？", answer="满99元包邮。",
        status="approved", created_at=datetime(2026, 10, 25, tzinfo=UTC),
    )]})
    monkeypatch.setattr(staging_repository, "list_candidates", rows)
    response = client[0].get("/api/kb/mining/staging", params=params)
    assert response.status_code == 200
    assert response.json() == {"total": 21, "items": [{
        "id": 9, "batch_no": "mine-test", "source_ref": "conv:3", "question": "邮费？",
        "answer": "满99元包邮。", "status": "approved", "created_at": "2026-10-25T00:00:00Z",
    }]}
    rows.assert_awaited_once_with(session, **expected)


@pytest.mark.parametrize("params", [
    {"status": "unknown"}, {"offset": -1}, {"limit": 0}, {"limit": 101}, {"batch_no": "x" * 65},
])
def test_staging_rejects_invalid_filters(client, params):
    assert client[0].get("/api/kb/mining/staging", params=params).status_code == 422


def test_staging_database_failure_is_503(client, monkeypatch):
    @asynccontextmanager
    async def offline():
        raise ConnectionRefusedError("private database address")
        yield
    monkeypatch.setattr(mining, "get_session", offline)
    response = client[0].get("/api/kb/mining/staging")
    assert response.status_code == 503
    assert "private" not in response.text


@pytest.mark.parametrize("result", [
    {"imported": 1, "vectorized": 1, "warning": None},
    {"imported": 1, "vectorized": 0, "warning": "已入库，请补跑待向量化块。"},
    {"imported": 1, "vectorized": None, "warning": "已入库，无法读取向量化完成数。"},
])
def test_approve_preserves_committed_result_even_when_vectorization_fails(client, monkeypatch, result):
    approve = AsyncMock(return_value=result)
    monkeypatch.setattr(mining, "approve_candidate", approve)
    response = client[0].post("/api/kb/mining/staging/9/approve")
    assert response.status_code == 200
    assert response.json() == result
    approve.assert_awaited_once_with(9)


def test_reject_returns_no_content(client, monkeypatch):
    reject = AsyncMock()
    monkeypatch.setattr(mining, "reject_candidate", reject)
    response = client[0].post("/api/kb/mining/staging/9/reject")
    assert response.status_code == 204
    assert response.content == b""
    reject.assert_awaited_once_with(9)


@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.parametrize("error,status", [
    (FileNotFoundError("候选问答不存在。"), 404),
    (ValueError("候选不在待审核状态，可能已经处理过。"), 409),
    (OperationalError("query", {}, Exception("private database error")), 503),
    (ConnectionRefusedError("private database address"), 503),
])
def test_review_maps_missing_conflict_and_database_errors(client, monkeypatch, action, error, status):
    monkeypatch.setattr(mining, f"{action}_candidate", AsyncMock(side_effect=error))
    response = client[0].post(f"/api/kb/mining/staging/9/{action}")
    assert response.status_code == status
    assert "private" not in response.text
    if status in {404, 409}:
        assert response.json()["detail"] == str(error)


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_review_rejects_nonpositive_id(client, action):
    assert client[0].post(f"/api/kb/mining/staging/0/{action}").status_code == 422


def test_candidate_conversation_returns_only_saved_dialog_fields(client, monkeypatch):
    from app.db.models import Message
    read = AsyncMock(return_value={'conversation_id': 3, 'messages': [Message(
        id=8, conversation_id=3, role='user', content='邮费？', created_at=datetime(2026, 10, 25, tzinfo=UTC),
    )]})
    monkeypatch.setattr(mining, 'get_candidate_conversation', read, raising=False)
    response = client[0].get('/api/kb/mining/staging/9/conversation')
    assert response.status_code == 200
    assert response.json() == {'conversation_id': 3, 'messages': [{
        'id': 8, 'role': 'user', 'content': '邮费？', 'created_at': '2026-10-25T00:00:00Z',
    }]}
    read.assert_awaited_once_with(9)


@pytest.mark.parametrize('error,status', [
    (FileNotFoundError('候选问答不存在。'), 404),
    (FileNotFoundError('来源会话不存在或已删除。'), 404),
    (ConnectionRefusedError('private database address'), 503),
])
def test_candidate_conversation_maps_missing_source_and_database_failure(client, monkeypatch, error, status):
    monkeypatch.setattr(mining, 'get_candidate_conversation', AsyncMock(side_effect=error), raising=False)
    response = client[0].get('/api/kb/mining/staging/9/conversation')
    assert response.status_code == status
    assert 'private' not in response.text
    if status == 404:
        assert response.json()['detail'] == str(error)


def test_candidate_conversation_rejects_nonpositive_candidate_id(client):
    assert client[0].get('/api/kb/mining/staging/0/conversation').status_code == 422


@pytest.mark.parametrize("sqlstate,constraint,status", [
    ("23505", "uq_knowledge_chunks_source_file_fingerprint", 409),
    ("23505", "other_unique_constraint", 503),
    ("23503", "uq_knowledge_chunks_source_file_fingerprint", 503),
])
def test_approve_only_reports_duplicate_for_knowledge_fingerprint_constraint(
    client, monkeypatch, sqlstate, constraint, status,
):
    # 模拟 asyncpg 经 SQLAlchemy 包装后的异常结构，验证 HTTP 错误转换。
    database_error = Exception("private database detail")
    database_error.sqlstate = sqlstate
    database_error.constraint_name = constraint
    driver_error = Exception("wrapped database error")
    driver_error.__cause__ = database_error
    error = IntegrityError("INSERT", {}, driver_error)
    monkeypatch.setattr(mining, "approve_candidate", AsyncMock(side_effect=error))
    response = client[0].post("/api/kb/mining/staging/9/approve")
    assert response.status_code == status
    if status == 409:
        assert response.json()["detail"] == "相同知识已存在，无需重复采纳。"
    else:
        assert response.json()["detail"] == "采纳失败，请检查 PostgreSQL 服务后刷新候选状态。"
