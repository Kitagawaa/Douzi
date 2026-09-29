from fastapi.testclient import TestClient

from app.knowledge_base import sources
from main import app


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
