"""客服知识查询工具：混合召回与精排后，将问答证据交给回答模型。"""

from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints

from app.knowledge_base import retrieval


@tool(response_format="content_and_artifact")
async def query_faq(
    keyword: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
        Field(description="用户咨询的型号参数、商品规格、运费、退货、会员权益等知识问题，可传完整原话"),
    ],
) -> tuple[dict, dict]:
    """查询知识库中的型号参数、商品规格、通用政策、规则、操作流程和使用说明，不需要订单号。
    命中返回问答原文及来源信息；未命中时不能编造政策。不是具体订单或物流查询。
    """
    # 与知识节点共用扩词检索，工具只负责整理返回内容。
    result = await retrieval.search_knowledge_with_expansion(keyword)
    # 快照放进 artifact，供后端保留本轮证据。
    chunks = result.snapshot()
    if result.status in ("no_hit", "low_score"):
        artifact = {"low_confidence": {
            "reason": "无有效召回证据" if result.status == "no_hit" else "最高精排分低于门槛",
            "top_score": result.top_score,
            "threshold": result.threshold,
            "retrieved_chunks": chunks,
        }}
    else:
        artifact = {"retrieved_chunks": chunks}
    references = result.hits
    if not references:
        return {"hits": [], "message": "没有找到相关知识"}, artifact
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
    }, artifact
