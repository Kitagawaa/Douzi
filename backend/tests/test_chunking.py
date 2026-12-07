from pathlib import Path

import pytest

from app.knowledge_base.chunking import recursive_split, split_sections, split_table_rows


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


def test_table_groups_complete_rows_and_repeats_header():
    header = "| 问题 | 时限 |\n| --- | --- |"
    rows = [f"| 问题{i} | 说明{i} |" for i in range(23)]

    pieces = split_table_rows(header + "\n" + "\n".join(rows), max_rows=10)

    assert [piece.splitlines()[:2] for piece in pieces] == [header.splitlines()] * 3
    assert [len(piece.splitlines()) - 2 for piece in pieces] == [10, 10, 3]
    assert [row for piece in pieces for row in piece.splitlines()[2:]] == rows


def test_short_table_and_non_table_stay_whole():
    table = "| 问题 | 时限 |\n| --- | --- |\n| 退款 | 三天 |"
    assert split_table_rows(table, 10) == [table]
    assert split_table_rows("这是正文。\n\n另一段。", 10) == ["这是正文。\n\n另一段。"]


def test_tables_and_surrounding_prose_keep_order():
    first = "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"
    second = "| C | D |\n| --- | --- |\n| 5 | 6 |"
    text = f"表前说明。\n\n{first}\n\n中间说明。\n\n{second}\n\n表后说明。"
    assert split_table_rows(text, 1) == [
        "表前说明。",
        "| A | B |\n| --- | --- |\n| 1 | 2 |",
        "| A | B |\n| --- | --- |\n| 3 | 4 |",
        "中间说明。", second, "表后说明。",
    ]


@pytest.mark.parametrize("max_rows", [0, -1])
def test_table_rejects_non_positive_row_limit(max_rows):
    with pytest.raises(ValueError, match="max_rows"):
        split_table_rows("正文", max_rows)
