import pytest
from fastapi.testclient import TestClient

from app.knowledge_base import sources
from app.knowledge_base import vectorization
from app.db import knowledge_repository
from sqlalchemy.exc import OperationalError
from main import app


def test_files_api_returns_database_file_summary(monkeypatch):
    async def files():
        return [{"source_file": "退货退款政策", "content_type": "policy", "chars": 100, "chunks": 2}]
    monkeypatch.setattr(knowledge_repository, "list_knowledge_files", files, raising=False)
    response = TestClient(app).get("/api/kb/files")
    assert response.status_code == 200
    assert response.json() == {"files": [{"source_file": "退货退款政策", "content_type": "policy", "chars": 100, "chunks": 2}]}


def test_upload_markdown_imports_then_vectorizes_only_its_chunks(monkeypatch):
    from app.knowledge_base import ingestion

    async def import_markdown(name, markdown, content_type):
        assert (name, markdown, content_type) == ("运费.md", "# 运费\n\n满 99 元包邮。", "配送规则")
        return {"chunk_ids": [41, 42], "skipped": 3}

    async def vectorize_ids(ids):
        assert ids == [41, 42]
        return 2

    monkeypatch.setattr(ingestion, "import_markdown", import_markdown)
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", vectorize_ids, raising=False)
    response = TestClient(app).post(
        "/api/kb/upload", params={"filename": "运费.md", "content_type": "  配送规则  "},
        content="# 运费\n\n满 99 元包邮。".encode(),
        headers={"content-type": "text/markdown"},
    )
    assert response.status_code == 200
    assert response.json() == {"source_file": "运费.md", "imported": 2, "skipped": 3, "vectorized": 2, "warning": None}


def test_upload_keeps_imported_chunks_pending_when_vectorization_fails(monkeypatch):
    from app.knowledge_base import ingestion

    async def import_markdown(*args):
        return {"chunk_ids": [41], "skipped": 2}

    async def vectorize_ids(ids):
        raise RuntimeError("private embedding failure")

    monkeypatch.setattr(ingestion, "import_markdown", import_markdown)
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", vectorize_ids, raising=False)
    async def completed(ids):
        assert ids == [41]
        return 0
    monkeypatch.setattr(knowledge_repository, "count_vectorized_chunks_by_ids", completed, raising=False)
    response = TestClient(app).post(
        "/api/kb/upload", params={"filename": "运费.md", "content_type": "policy"},
        content=b"# shipping\n\nanswer",
    )
    assert response.status_code == 200
    assert response.json()["imported"] == 1
    assert response.json()["skipped"] == 2
    assert response.json()["warning"]
    assert "private" not in response.text


def test_upload_reports_completed_chunks_after_partial_vectorization_failure(monkeypatch):
    from app.knowledge_base import ingestion
    async def imported(*args):
        return {"chunk_ids": [41, 42], "skipped": 3}
    async def partial_failure(ids):
        raise ConnectionError("failure after first completed chunk")
    async def completed(ids):
        assert ids == [41, 42]
        return 1
    monkeypatch.setattr(ingestion, "import_markdown", imported)
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", partial_failure)
    monkeypatch.setattr(knowledge_repository, "count_vectorized_chunks_by_ids", completed, raising=False)
    response = TestClient(app).post("/api/kb/upload", params={"filename": "运费.md", "content_type": "policy"},
                                    content=b"# shipping\n\nanswer")
    assert response.status_code == 200
    assert response.json()["vectorized"] == 1
    assert response.json()["imported"] == 2
    assert response.json()["skipped"] == 3
    assert response.json()["warning"]


def test_upload_does_not_claim_zero_when_completion_count_is_unavailable(monkeypatch):
    from app.knowledge_base import ingestion
    async def imported(*args):
        return {"chunk_ids": [41], "skipped": 0}
    async def failure(*args):
        raise ConnectionError("vector service offline")
    async def unavailable(*args):
        raise OperationalError("SELECT", None, Exception("database offline"))
    monkeypatch.setattr(ingestion, "import_markdown", imported)
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", failure)
    monkeypatch.setattr(knowledge_repository, "count_vectorized_chunks_by_ids", unavailable, raising=False)
    response = TestClient(app).post("/api/kb/upload", params={"filename": "运费.md", "content_type": "policy"},
                                    content=b"# shipping\n\nanswer")
    assert response.status_code == 200
    assert response.json()["vectorized"] is None
    assert response.json()["imported"] == 1
    assert response.json()["warning"]


def test_repeated_upload_succeeds_without_vectorizing(monkeypatch):
    from app.knowledge_base import ingestion
    async def import_markdown(*args):
        return {"chunk_ids": [], "skipped": 3}
    async def must_not_vectorize(*args):
        raise AssertionError("重复块不得触发向量化")
    monkeypatch.setattr(ingestion, "import_markdown", import_markdown)
    monkeypatch.setattr(vectorization, "vectorize_chunk_ids", must_not_vectorize)
    response = TestClient(app).post("/api/kb/upload", params={"filename": "运费.md", "content_type": "policy"},
                                    content=b"# shipping\n\nanswer")
    assert response.status_code == 200
    assert response.json() == {"source_file": "运费.md", "imported": 0, "skipped": 3, "vectorized": 0, "warning": None}


@pytest.mark.parametrize("filename,content_type,body,status", [
    ("../outside.md", "policy", b"# Good\n\nBody", 400),
    ("notes.txt", "policy", b"# Good\n\nBody", 400),
    ("notes.md", " ", b"# Good\n\nBody", 400),
    ("notes.md", "类型" * 17, b"# Good\n\nBody", 400),
    ("notes.md", "policy", b"\xff", 400),
    ("notes.md", "policy", b"   ", 400),
    ("notes.md", "policy", b"x" * (2 * 1024 * 1024 + 1), 413),
], ids=["path", "extension", "blank-type", "long-type", "utf8", "empty", "size"])
def test_upload_rejects_invalid_file_before_import(monkeypatch, filename, content_type, body, status):
    from app.knowledge_base import ingestion

    async def should_not_import(*args):
        raise AssertionError("invalid input must not be imported")

    monkeypatch.setattr(ingestion, "import_markdown", should_not_import)
    response = TestClient(app).post(
        "/api/kb/upload", params={"filename": filename, "content_type": content_type}, content=body,
    )
    assert response.status_code == status


def test_delete_file_api_returns_204_and_handles_missing_or_milvus_failure(monkeypatch):
    from app.knowledge_base import management
    async def success(source_file):
        assert source_file == "售后政策"
    monkeypatch.setattr(management, "delete_knowledge_file", success, raising=False)
    client = TestClient(app)
    assert client.delete("/api/kb/files/售后政策").status_code == 204

    async def missing(*args):
        raise FileNotFoundError("missing")
    monkeypatch.setattr(management, "delete_knowledge_file", missing)
    assert client.delete("/api/kb/files/售后政策").status_code == 404

    async def offline(*args):
        raise ConnectionError("private Milvus address")
    monkeypatch.setattr(management, "delete_knowledge_file", offline)
    response = client.delete("/api/kb/files/售后政策")
    assert response.status_code == 502
    assert "private" not in response.text


def test_file_chunks_api_returns_saved_fields_and_missing_file(monkeypatch):
    from app.db.models import KnowledgeChunk
    async def chunks(source_file):
        if source_file != "退货退款政策":
            return []
        return [KnowledgeChunk(
            id=8, source_file=source_file, category="退货政策", questions="退款",
            answer="旧正文。", section_path="退货政策 / 退款", content_type="policy",
            is_key_clause=True, prev_chunk_id=None, next_chunk_id=None,
            vector_id="8", vectorize_status="done",
        )]
    monkeypatch.setattr(knowledge_repository, "list_file_chunks", chunks, raising=False)
    client = TestClient(app)
    response = client.get("/api/kb/files/退货退款政策/chunks")
    assert response.status_code == 200
    result = response.json()
    assert result["source_file"] == "退货退款政策"
    assert result["total"] == 1
    assert result["chunks"][0]["id"] == 8
    assert result["chunks"][0]["answer"] == "旧正文。"
    assert result["chunks"][0]["vectorize_status"] == "done"
    assert client.get("/api/kb/files/不存在/chunks").status_code == 404


@pytest.mark.parametrize("endpoint,method", [
    ("/api/kb/files", "list_knowledge_files"),
    ("/api/kb/files/退货退款政策/chunks", "list_file_chunks"),
])
def test_file_queries_report_database_unavailable(monkeypatch, endpoint, method):
    async def unavailable(*args):
        raise OperationalError("query", {}, Exception("private details"))
    monkeypatch.setattr(knowledge_repository, method, unavailable, raising=False)
    response = TestClient(app).get(endpoint)
    assert response.status_code == 503
    assert "private" not in response.text


@pytest.mark.parametrize("completed", [0, 2])
def test_vectorize_endpoint_returns_completed_count(monkeypatch, completed):
    async def vectorize():
        return completed
    monkeypatch.setattr(vectorization, "vectorize_pending", vectorize)
    response = TestClient(app).post("/api/kb/vectorize")
    assert response.status_code == 200
    assert response.json() == {"completed": completed}


def test_vectorize_failure_allows_rerun(monkeypatch):
    calls = 0
    async def vectorize():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("private upstream error")
        return 1
    monkeypatch.setattr(vectorization, "vectorize_pending", vectorize)
    client = TestClient(app)
    response = client.post("/api/kb/vectorize")
    assert response.status_code == 502
    assert "已完成的块保留" in response.json()["detail"]
    assert "private" not in response.text
    assert client.post("/api/kb/vectorize").json() == {"completed": 1}


def test_status_returns_saved_counts(monkeypatch):
    async def status():
        return {"total": 3, "pending": 2, "done": 1}
    monkeypatch.setattr(knowledge_repository, "knowledge_status", status, raising=False)
    response = TestClient(app).get("/api/kb/status")
    assert response.status_code == 200
    assert response.json() == {"total": 3, "pending": 2, "done": 1}


def test_status_failure_does_not_report_zero_or_break_materials(monkeypatch):
    async def status():
        raise OperationalError("query", {}, Exception("private connection details"))
    monkeypatch.setattr(knowledge_repository, "knowledge_status", status, raising=False)
    client = TestClient(app)
    response = client.get("/api/kb/status")
    assert response.status_code == 503
    assert response.json() == {"detail": "无法读取知识库状态，请检查 PostgreSQL 服务。"}
    assert client.get("/api/kb/sources").status_code == 200


def test_sources_counts_current_markdown_chunks(tmp_path, monkeypatch):
    markdown = "# 商品\n\n## 发货\n\n48 小时内发货。\n\n## 运费\n\n满 99 元包邮。\n"
    (tmp_path / "faq.md").write_text(markdown, encoding="utf-8")
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"faq.md": "faq"})

    response = TestClient(app).get("/api/kb/sources")

    assert response.status_code == 200
    assert response.json() == {"sources": [{
        "file": "faq.md", "content_type": "faq", "present": True,
        "chars": len(markdown), "lines": len(markdown.splitlines()),
        "chunks": 2, "error": None,
    }]}


def test_sources_reports_missing_file_without_zero_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"missing.md": "policy"})

    response = TestClient(app).get("/api/kb/sources")

    assert response.status_code == 200
    item = response.json()["sources"][0]
    assert item["present"] is False
    assert item["chars"] is None
    assert item["lines"] is None
    assert item["chunks"] is None
    assert item["error"] == "材料文件不存在。"


def test_sources_continues_when_one_file_cannot_be_read(tmp_path, monkeypatch):
    (tmp_path / "bad.md").write_bytes(b"\xff")
    (tmp_path / "good.md").write_text("# 正常\n\n正文。", encoding="utf-8")
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"bad.md": "manual", "good.md": "faq"})

    response = TestClient(app).get("/api/kb/sources")

    assert response.status_code == 200
    bad, good = response.json()["sources"]
    assert bad["present"] is True
    assert bad["chunks"] is None
    assert bad["error"]
    assert good["chunks"] == 1
    assert good["error"] is None


def test_preview_returns_original_and_matching_chunks(tmp_path, monkeypatch):
    markdown = "# 商品\n\n## 运费\n\n满 99 元包邮。\n"
    (tmp_path / "faq.md").write_text(markdown, encoding="utf-8")
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"faq.md": "faq"})

    response = TestClient(app).get("/api/kb/preview", params={"file": "faq.md"})

    assert response.status_code == 200
    result = response.json()
    assert result["markdown"] == markdown
    assert result["file"] == "faq.md"
    assert result["content_type"] == "faq"
    assert result["total"] == 1
    assert result["chunks"] == [{
        "index": 1, "category": "商品", "questions": "运费",
        "source_file": None,
        "answer": "满 99 元包邮。", "section_path": "商品 / 运费",
        "content_type": "faq", "is_key_clause": False,
        "is_table": False, "is_long_text_split": False, "has_sentence_overlap": False,
        "chars": len("满 99 元包邮。"),
    }]


def test_preview_rejects_paths_outside_material_list():
    response = TestClient(app).get("/api/kb/preview", params={"file": "../sources.py"})
    assert response.status_code == 400


def test_preview_exposes_key_clause_with_clean_titles(tmp_path, monkeypatch):
    markdown = "# 商品\n\n## 运费 [关键条款]\n\n满 99 元包邮。"
    (tmp_path / "faq.md").write_text(markdown, encoding="utf-8")
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"faq.md": "faq"})
    response = TestClient(app).get("/api/kb/preview", params={"file": "faq.md"})
    assert response.status_code == 200
    result = response.json()
    assert result["markdown"] == markdown
    assert result["chunks"][0]["is_key_clause"] is True
    assert result["chunks"][0]["questions"] == "运费"
    assert result["chunks"][0]["section_path"] == "商品 / 运费"


def test_preview_exposes_actual_split_features(tmp_path, monkeypatch):
    markdown = "# 售后\n\n" + "退款按原支付渠道退回。" * 60 + "\n\n| 问题 | 时限 |\n| --- | --- |\n| 退款 | 三天 |"
    (tmp_path / "manual.md").write_text(markdown, encoding="utf-8")
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"manual.md": "manual"})
    response = TestClient(app).get("/api/kb/preview", params={"file": "manual.md"})
    assert response.status_code == 200
    chunks = response.json()["chunks"]
    assert [chunk["is_table"] for chunk in chunks] == [False, False, True]
    assert [chunk["is_long_text_split"] for chunk in chunks] == [True, True, False]
    assert [chunk["has_sentence_overlap"] for chunk in chunks] == [False, True, False]


def test_preview_reports_missing_material(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"missing.md": "policy"})
    response = TestClient(app).get("/api/kb/preview", params={"file": "missing.md"})
    assert response.status_code == 404


def test_preview_reports_unreadable_material(tmp_path, monkeypatch):
    (tmp_path / "bad.md").write_bytes(b"\xff")
    monkeypatch.setattr(sources, "KB_DIR", tmp_path)
    monkeypatch.setattr(sources, "SOURCE_TYPES", {"bad.md": "manual"})
    response = TestClient(app).get("/api/kb/preview", params={"file": "bad.md"})
    assert response.status_code == 500
    assert "UTF-8" in response.json()["detail"]


def test_delete_chunk_api_returns_204_and_handles_missing_or_milvus_failure(monkeypatch):
    from app.knowledge_base import management
    async def success(source_file, chunk_id):
        assert (source_file, chunk_id) == ("售后政策", 8)
    monkeypatch.setattr(management, "delete_knowledge_chunk", success, raising=False)
    client = TestClient(app)
    assert client.delete("/api/kb/files/售后政策/chunks/8").status_code == 204

    async def missing(*args):
        raise FileNotFoundError("missing")
    monkeypatch.setattr(management, "delete_knowledge_chunk", missing)
    assert client.delete("/api/kb/files/售后政策/chunks/8").status_code == 404

    async def offline(*args):
        raise ConnectionError("private Milvus address")
    monkeypatch.setattr(management, "delete_knowledge_chunk", offline)
    response = client.delete("/api/kb/files/售后政策/chunks/8")
    assert response.status_code == 502
    assert "private" not in response.text
