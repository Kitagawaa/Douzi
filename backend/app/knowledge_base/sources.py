"""知识材料清单及其内容类型。"""

from dataclasses import asdict
from pathlib import Path

from app.knowledge_base.documents import build_chunks


KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"

SOURCE_TYPES = {
    "product-faq.md": "faq",
    "returns-policy.md": "policy",
    "after-sales-manual.md": "manual",
    "product-specs.md": "spec",
    "member-benefits.md": "policy",
    "billing-shipping.md": "policy",
}

# 知识管理使用的中文文件名称；source_file 不参与向量化。
SOURCE_NAMES = {
    "product-faq.md": "商品与购物 FAQ",
    "returns-policy.md": "退货退款政策",
    "after-sales-manual.md": "售后手册",
    "product-specs.md": "商品规格手册",
    "member-benefits.md": "会员权益",
    "billing-shipping.md": "开票与配送",
}


def list_source_materials() -> list[dict]:
    """读取约定材料并统计预览块数，不写库、不调用向量服务。"""
    materials = []
    for filename, content_type in SOURCE_TYPES.items():
        path = KB_DIR / filename
        item = {
            "file": filename,
            "content_type": content_type,
            "present": path.is_file(),
            "chars": None,
            "lines": None,
            "chunks": None,
            "error": None,
        }
        if not item["present"]:
            item["error"] = "材料文件不存在。"
        else:
            try:
                markdown = path.read_text(encoding="utf-8")
                item["chars"] = len(markdown)
                item["lines"] = len(markdown.splitlines())
                item["chunks"] = len(build_chunks(markdown, content_type))
            except (OSError, UnicodeError):
                # 单份材料不可读不影响其余材料；未知数量不填成 0。
                item["error"] = "材料读取失败，请检查文件权限和 UTF-8 编码。"
        materials.append(item)
    return materials


def preview_source(filename: str) -> dict:
    """同一次文件读取生成原文和切块结果，文件名必须来自材料清单。"""
    if filename not in SOURCE_TYPES:
        raise ValueError("文件不在材料清单中。")
    content_type = SOURCE_TYPES[filename]
    markdown = (KB_DIR / filename).read_text(encoding="utf-8")
    chunks = build_chunks(markdown, content_type, source_file=SOURCE_NAMES.get(filename))
    return {
        "file": filename,
        "content_type": content_type,
        "markdown": markdown,
        "chars": len(markdown),
        "lines": len(markdown.splitlines()),
        "total": len(chunks),
        "chunks": [
            {"index": index, **asdict(chunk), "chars": len(chunk.answer)}
            for index, chunk in enumerate(chunks, 1)
        ],
    }
