"""客服知识查询工具：混合召回与精排后，将问答证据交给回答模型。"""

from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints

from app.core import query_rewrite
from app.knowledge_base import retrieval


# 是否启用问题改写：当前关闭，直接用工具收到的问题检索。
QUERY_REWRITE_ENABLED = False


@tool(response_format="content_and_artifact")
async def query_faq(
    keyword: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
        Field(description="用户咨询的型号参数、商品规格、运费、退货、会员权益等知识问题，可传完整原话"),
    ],
) -> tuple[dict, dict | None]:
    """查询知识库中的型号参数、商品规格、通用政策、规则、操作流程和使用说明，不需要订单号。
    命中返回问答原文及来源信息；未命中时不能编造政策。不是具体订单或物流查询。
    """
    if QUERY_REWRITE_ENABLED:
        rewritten = await query_rewrite.rewrite(keyword)
        # 标准问题用于向量与精排，扩展词只追加给 BM25。
        bm25_text = " ".join([rewritten.standard, *rewritten.expanded])
        result = await retrieval.search_knowledge_result(rewritten.standard, bm25_text=bm25_text)
    else:
        result = await retrieval.search_knowledge_result(keyword)
    # artifact 仅供后端记录，被过滤的证据不进入模型可见内容或引用。
    artifact = None
    if result.status in ("no_hit", "low_score"):
        artifact = {"low_confidence": {  # 低置信度诊断，供后端后续写入问题池。
            # 判定证据不足的原因：无有效候选，或最高精排分低于门槛。
            "reason": "无有效召回证据" if result.status == "no_hit" else "最高精排分低于门槛",
            "top_score": result.top_score,  # 本次最高精排分；无有效候选时为 None。
            "threshold": result.threshold,  # 本次实际使用的精排分数门槛。
            "retrieved_chunks": [  # 门槛过滤前的精排证据快照；无候选时为空列表。
                {
                    "chunk_id": item["id"],  # PostgreSQL 知识块 ID。
                    "source_file": item.get("source_file"),  # 来源文件或来源名称，可为空。
                    "section_path": item.get("section_path") or "",  # 原文所属章节路径。
                    "question": item["questions"],  # 知识块中的问题或标题。
                    "answer": item["answer"],  # 本次检索时的答案原文，供后续复盘。
                    "score": item["score"],  # 该知识块的精排分，不是 RRF 或 COSINE 分数。
                }
                for item in result.retrieved_chunks
            ],
        }}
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
