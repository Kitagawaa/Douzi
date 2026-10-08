"""客服知识查询工具：复用检索流程，返回 Ch03 的问答格式。"""

from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints

from app.knowledge_base import retrieval


@tool
async def query_faq(
    keyword: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
        Field(description="用户咨询的运费、退货、会员权益等通用知识问题，可传完整原话"),
    ],
) -> dict:
    """查询知识库中的通用政策、规则、操作流程和使用说明，不需要订单号。
    命中返回问答原文；未命中时不能编造政策。不是具体订单或物流查询。
    """
    references = await retrieval.search_knowledge(keyword, top_k=5)
    if not references:
        return {"hits": [], "message": "没有找到相关知识"}
    return {
        "hits": [
            {"question": item["questions"], "answer": item["answer"]}
            for item in references
        ]
    }
