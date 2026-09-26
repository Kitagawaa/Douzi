from pathlib import Path

from app.knowledge_base.chunking import recursive_split, split_sections


def test_split_sections_preserves_nested_headings_and_body():
    markdown = """# 退货政策

## 无理由退货

### 适用范围

签收后七天内可申请。

### 退款时效

审核通过后原路退回。
"""

    sections = split_sections(markdown)

    assert len(sections) == 2
    assert sections[0].metadata == {
        "h1": "退货政策", "h2": "无理由退货", "h3": "适用范围",
    }
    assert sections[0].page_content == "签收后七天内可申请。"
    assert sections[1].metadata == {
        "h1": "退货政策", "h2": "无理由退货", "h3": "退款时效",
    }
    assert sections[1].page_content == "审核通过后原路退回。"


def test_split_sections_reads_returns_policy_without_losing_key_clauses():
    source = Path(__file__).resolve().parents[1] / "data/kb/returns-policy.md"

    sections = split_sections(source.read_text(encoding="utf-8"))

    scope = next(section for section in sections if section.metadata.get("h3") == "适用范围")
    assert scope.metadata["h2"] == "无理由退货"
    assert "自签收之日起 7 天内" in scope.page_content
    assert any("定金支付后" in section.page_content for section in sections)


def test_long_text_splits_at_sentence_boundaries():
    text = "第一句内容。第二句内容。第三句内容。"

    pieces = recursive_split(text, chunk_size=12)

    assert pieces == ["第一句内容。第二句内容。", "第三句内容。"]
