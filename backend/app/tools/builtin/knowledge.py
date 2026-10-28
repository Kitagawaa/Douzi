"""客服知识查询工具：混合召回与精排后，将问答证据交给回答模型。"""

from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints

from app.config import settings
from app.core import query_rewrite
from app.knowledge_base import retrieval


@tool
async def query_faq(
    keyword: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
        Field(description="用户咨询的型号参数、商品规格、运费、退货、会员权益等知识问题，可传完整原话"),
    ],
) -> dict:
    """查询知识库中的型号参数、商品规格、通用政策、规则、操作流程和使用说明，不需要订单号。
    命中返回问答原文及来源信息；未命中时不能编造政策。不是具体订单或物流查询。
    """
    if settings.query_rewrite_enabled:
        rewritten = await query_rewrite.rewrite(keyword)
        # 标准问题用于向量与精排，扩展词只追加给 BM25。
        bm25_text = " ".join([rewritten.standard, *rewritten.expanded])
        references = await retrieval.search_knowledge(rewritten.standard, bm25_text=bm25_text)
    else:
        references = await retrieval.search_knowledge(keyword)
    if not references:
        return {"hits": [], "message": "没有找到相关知识"}
    # 最相关的两条分别放首尾，其余向中间排列；检索层仍保持分数降序。
    references = references[::2] + references[1::2][::-1]
    return {
        "hits": [
            {
                # 保留知识标识和来源，供后续统一编号及展示引用。
                "chunk_id": item["id"],
                "source_file": item.get("source_file"),
                "section_path": item.get("section_path") or "",
                "question": item["questions"],
                "answer": item["answer"],
            }
            for item in references
        ]
    }
