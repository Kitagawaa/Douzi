import pytest

from scripts import build_kb


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_build_kb_uses_incremental_import_for_every_file_on_rerun(tmp_path, monkeypatch, capsys):
    (tmp_path / "policy.md").write_text(
        "# 售后政策\n\n## 退款\n\n可以退款。\n\n## 运费\n\n买家承担。",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_kb, "KB_DIR", tmp_path)
    (tmp_path / "faq.md").write_text("# FAQ\n\n## 配送\n\n按时配送。", encoding="utf-8")
    monkeypatch.setattr(build_kb, "SOURCE_TYPES", {"policy.md": "policy", "faq.md": "faq"})
    monkeypatch.setattr(build_kb, "SOURCE_NAMES", {"policy.md": "售后政策", "faq.md": "常见问答"})

    calls = []
    async def import_markdown(filename, markdown, content_type):
        calls.append((filename, markdown, content_type))
        return {"chunk_ids": [10] if len(calls) <= 2 else [], "skipped": 0 if len(calls) <= 2 else 1}
    monkeypatch.setattr(build_kb, "import_markdown", import_markdown, raising=False)
    await build_kb.main()
    (tmp_path / "faq.md").write_text("# FAQ\n\n## 配送\n\n新规则。", encoding="utf-8")
    await build_kb.main()
    assert [call[0] for call in calls] == ["售后政策", "常见问答", "售后政策", "常见问答"]
    assert calls[0][2] == "policy"
    assert "新规则" in calls[3][1]
    assert "跳过 1" in capsys.readouterr().out
