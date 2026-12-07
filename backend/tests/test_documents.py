from pathlib import Path

from app.knowledge_base.documents import build_chunks


def test_key_clause_marker_is_removed_and_inherited_by_split_chunks():
    markdown = "# 售后\n\n## 退款 [关键条款]\n\n### 时效\n\n第一句内容。第二句内容。第三句内容。\n\n## 普通说明\n\n咨询客服。"
    chunks = build_chunks(markdown, "policy", chunk_size=12, overlap=6)

    assert len(chunks) == 3
    assert all(chunk.is_key_clause for chunk in chunks[:2])
    assert all(chunk.questions == "时效" for chunk in chunks[:2])
    assert all(chunk.category == "售后 / 退款" for chunk in chunks[:2])
    assert all(chunk.section_path == "售后 / 退款 / 时效" for chunk in chunks[:2])
    assert chunks[-1].is_key_clause is False


def test_key_clause_only_recognizes_a_heading_suffix():
    chunks = build_chunks("# 售后\n\n## 退款时效\n\n正文提到 [关键条款]。", "policy")
    assert chunks[0].is_key_clause is False
    assert chunks[0].answer == "正文提到 [关键条款]。"


def test_key_clause_marker_applies_to_every_table_piece():
    rows = "\n".join(f"| 问题{i} | 三天 |" for i in range(21))
    markdown = f"# 售后\n\n## 时限 [关键条款]\n\n| 问题 | 时限 |\n| --- | --- |\n{rows}"
    chunks = build_chunks(markdown, "manual")
    assert len(chunks) == 2
    assert all(chunk.is_key_clause for chunk in chunks)
    assert all(chunk.questions == "时限" for chunk in chunks)


def test_build_chunks_maps_nested_titles_and_body():
    markdown = """# 售后政策

## 运费说明

退货运费由买家承担。

### 质量问题

质量问题由平台承担运费。
"""

    chunks = build_chunks(markdown, content_type="policy")

    assert [(chunk.category, chunk.questions, chunk.answer, chunk.section_path)
            for chunk in chunks] == [
        ("售后政策", "运费说明", "退货运费由买家承担。", "售后政策 / 运费说明"),
        ("售后政策 / 运费说明", "质量问题", "质量问题由平台承担运费。",
         "售后政策 / 运费说明 / 质量问题"),
    ]
    assert all(chunk.content_type == "policy" for chunk in chunks)
    assert all(not chunk.is_table and not chunk.is_long_text_split
               and not chunk.has_sentence_overlap for chunk in chunks)


def test_build_chunks_keeps_faq_question_and_short_manual_table():
    source_dir = Path(__file__).resolve().parents[1] / "data/kb"
    faq = build_chunks((source_dir / "product-faq.md").read_text(encoding="utf-8"), "faq")
    manual = build_chunks((source_dir / "after-sales-manual.md").read_text(encoding="utf-8"), "manual")

    shipping = next(chunk for chunk in faq if chunk.questions == "运费怎么算")
    tables = [chunk for chunk in manual if chunk.questions == "常见问题处理时限"]
    assert shipping.category == "商品与购物 FAQ"
    assert "满 99 元包邮" in shipping.answer
    assert len(tables) == 1
    assert tables[0].answer.count("| 退款 |") == 1
    assert all("| 问题类型 | 首次响应 | 处理时限 |" in table.answer for table in tables)
    assert "| 其他 | 4 小时 | 7 个工作日 |" in tables[-1].answer


def test_build_chunks_preserves_titles_on_each_long_section_piece():
    markdown = "# 售后政策\n\n## 退款时效\n\n第一句内容。第二句内容。第三句内容。"

    chunks = build_chunks(markdown, content_type="policy", chunk_size=12, overlap=6,
                          source_file="退货退款政策")

    assert [chunk.answer for chunk in chunks] == [
        "第一句内容。第二句内容。", "第二句内容。第三句内容。",
    ]
    assert all(chunk.category == "售后政策" for chunk in chunks)
    assert all(chunk.questions == "退款时效" for chunk in chunks)
    assert all(chunk.section_path == "售后政策 / 退款时效" for chunk in chunks)
    assert all(chunk.content_type == "policy" for chunk in chunks)
    assert all(chunk.is_long_text_split and not chunk.is_table for chunk in chunks)
    assert all(chunk.source_file == "退货退款政策" for chunk in chunks)
    assert [chunk.has_sentence_overlap for chunk in chunks] == [False, True]


def test_build_chunks_splits_table_by_rows_not_characters():
    rows = "\n".join(f"| 问题{i} | 处理说明{i} |" for i in range(30))
    markdown = f"# 售后政策\n\n## 处理时限\n\n| 问题 | 时限 |\n| --- | --- |\n{rows}"

    chunks = build_chunks(markdown, content_type="policy", chunk_size=40)

    assert len(chunks) == 2
    assert [len(chunk.answer.splitlines()) - 2 for chunk in chunks] == [20, 10]
    assert all("| 问题 | 时限 |" in chunk.answer for chunk in chunks)
    assert "| 问题29 | 处理说明29 |" in chunks[-1].answer
    assert all(chunk.section_path == "售后政策 / 处理时限" for chunk in chunks)
    assert all(chunk.is_table and not chunk.is_long_text_split
               and not chunk.has_sentence_overlap for chunk in chunks)


def test_build_chunks_splits_long_prose_around_a_table():
    table = "| 问题 | 时限 |\n| --- | --- |\n| 退款 | 三天 |"
    markdown = f"# 售后\n\n## 时限\n\n第一句内容。第二句内容。第三句内容。\n\n{table}\n\n表后说明。"

    chunks = build_chunks(markdown, "policy", chunk_size=12, overlap=6)

    assert [chunk.answer for chunk in chunks] == [
        "第一句内容。第二句内容。", "第二句内容。第三句内容。", table, "表后说明。",
    ]
    assert all(chunk.questions == "时限" for chunk in chunks)
    assert [chunk.is_table for chunk in chunks] == [False, False, True, False]
    assert [chunk.is_long_text_split for chunk in chunks] == [True, True, False, False]
    assert [chunk.has_sentence_overlap for chunk in chunks] == [False, True, False, False]


def test_disabled_overlap_does_not_add_text_or_label():
    markdown = "# 售后\n\n第一句内容。第二句内容。第三句内容。"
    chunks = build_chunks(markdown, "policy", chunk_size=12, overlap=0)
    assert [chunk.answer for chunk in chunks] == ["第一句内容。第二句内容。", "第三句内容。"]
    assert all(not chunk.has_sentence_overlap for chunk in chunks)
