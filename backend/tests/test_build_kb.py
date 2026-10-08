import pytest

from scripts import build_kb


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_build_kb_inserts_each_chunk_and_skips_rerun(tmp_path, monkeypatch, capsys):
    (tmp_path / "policy.md").write_text(
        "# 售后政策\n\n## 退款\n\n可以退款。\n\n## 运费\n\n买家承担。",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_kb, "KB_DIR", tmp_path)
    (tmp_path / "faq.md").write_text("# FAQ\n\n## 配送\n\n按时配送。", encoding="utf-8")
    monkeypatch.setattr(build_kb, "SOURCE_TYPES", {"policy.md": "policy", "faq.md": "faq"})
    monkeypatch.setattr(build_kb, "SOURCE_NAMES", {"policy.md": "售后政策", "faq.md": "常见问答"})

    saved = []
    neighbors = []

    async def count_existing(content_types):
        assert content_types == {"policy", "faq"}
        return len(saved)

    async def insert(chunk):
        saved.append(chunk)
        return len(saved)

    async def set_neighbors(chunk_id, prev_id, next_id):
        neighbors.append((chunk_id, prev_id, next_id))

    monkeypatch.setattr(build_kb.knowledge_repository, "count_chunks_by_content_types", count_existing)
    monkeypatch.setattr(build_kb.knowledge_repository, "insert_knowledge_chunk", insert)
    monkeypatch.setattr(build_kb.knowledge_repository, "set_chunk_neighbors", set_neighbors, raising=False)

    await build_kb.main()
    assert [chunk.source_file for chunk in saved] == ["售后政策", "售后政策", "常见问答"]
    await build_kb.main()

    assert [chunk.questions for chunk in saved] == ["退款", "运费", "配送"]
    assert neighbors == [(1, None, 2), (2, 1, None), (3, None, None)]
    assert "已存在" in capsys.readouterr().out
