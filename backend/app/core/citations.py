"""为本轮 FAQ 证据统一编号，生成模型与前端共用的来源快照。"""

import json
from dataclasses import replace

from pydantic import TypeAdapter
from typing_extensions import TypedDict

from app.tools.engine import ToolRun


class Citation(TypedDict):
    n: int
    chunk_id: int
    source_file: str | None
    section_path: str
    question: str
    answer: str


_CITATION_ADAPTER = TypeAdapter(Citation)


def prepare_citations(tool_runs: list[ToolRun]) -> tuple[list[ToolRun], list[Citation]]:
    """读取各 ToolRun 内 ToolMessage.content 中的 hits，为本轮知识统一编号。

    按工具调用和证据出现顺序分配 n，重复知识沿用首次编号及原文，不修改输入对象。
    返回二元组：第一项是更新后的 ToolRun 列表，第二项是带编号、按知识块去重的引用列表。
    """
    updated = []
    by_chunk: dict[int, Citation] = {}
    for run in tool_runs:
        if run.name != "query_faq" or not run.ok:
            updated.append(run)
            continue
        # content 是 JSON 字符串，解析后才能读取其中的 hits；artifact 不参与编号。
        payload = json.loads(run.tool_message.content)
        if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
            raise ValueError("FAQ 工具结果必须包含 hits 列表。")
        if not payload["hits"]:
            updated.append(run)
            continue

        numbered = []
        for hit in payload["hits"]:
            if not isinstance(hit, dict):
                raise ValueError("FAQ 命中结果必须是对象。")
            # 校验来源字段，避免把缺字段或错误类型的成功结果当成有效证据。
            citation = _CITATION_ADAPTER.validate_python(
                {**hit, "n": len(by_chunk) + 1}, strict=True,
            )
            chunk_id = citation["chunk_id"]
            if chunk_id not in by_chunk:
                by_chunk[chunk_id] = citation
            numbered.append(by_chunk[chunk_id])

        # 仅替换正文，保留调用 ID、消息元数据及工具执行诊断字段。
        message = run.tool_message.model_copy(update={
            "content": json.dumps({**payload, "hits": numbered}, ensure_ascii=False),
        })
        updated.append(replace(run, tool_message=message))
    # 第一项 updated 仍是完整 ToolRun 列表，其内部 hits 已补 n，artifact 原样保留。
    # 第二项是 list[Citation]，只含去重后的编号和知识正文、来源，供前端展示引用。
    # 调用处 tool_runs, citations = prepare_citations(tool_runs) 按位置接收这两项。
    return updated, list(by_chunk.values())
