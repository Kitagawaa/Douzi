from pathlib import Path

from app.knowledge_base.documents import build_chunks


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


def test_build_chunks_keeps_faq_question_and_whole_table():
    source_dir = Path(__file__).resolve().parents[1] / "data/kb"
    faq = build_chunks((source_dir / "product-faq.md").read_text(encoding="utf-8"), "faq")
    manual = build_chunks((source_dir / "after-sales-manual.md").read_text(encoding="utf-8"), "manual")

    shipping = next(chunk for chunk in faq if chunk.questions == "运费怎么算")
    table = next(chunk for chunk in manual if chunk.questions == "常见问题处理时限")
    assert shipping.category == "商品与购物 FAQ"
    assert "满 99 元包邮" in shipping.answer
    assert table.answer.count("| 退款 |") == 1
    assert "| 问题类型 | 首次响应 | 处理时限 |" in table.answer
    assert "| 其他 | 4 小时 | 7 个工作日 |" in table.answer


def test_build_chunks_preserves_titles_on_each_long_section_piece():
    markdown = "# 售后政策\n\n## 退款时效\n\n第一句内容。第二句内容。第三句内容。"

    chunks = build_chunks(markdown, content_type="policy", chunk_size=12, overlap=6)

    assert [chunk.answer for chunk in chunks] == [
        "第一句内容。第二句内容。", "第二句内容。第三句内容。",
    ]
    assert all(chunk.category == "售后政策" for chunk in chunks)
    assert all(chunk.questions == "退款时效" for chunk in chunks)
    assert all(chunk.section_path == "售后政策 / 退款时效" for chunk in chunks)
    assert all(chunk.content_type == "policy" for chunk in chunks)


def test_build_chunks_keeps_long_table_intact_until_table_splitting_is_supported():
    rows = "\n".join(f"| 问题{i} | 处理说明{i} |" for i in range(30))
    markdown = f"# 售后政策\n\n## 处理时限\n\n| 问题 | 时限 |\n| --- | --- |\n{rows}"

    chunks = build_chunks(markdown, content_type="policy", chunk_size=40)

    assert len(chunks) == 1
    assert "| 问题 | 时限 |" in chunks[0].answer
    assert "| 问题29 | 处理说明29 |" in chunks[0].answer
