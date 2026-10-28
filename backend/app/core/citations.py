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
    """按调用及证据顺序编号；重复知识共用首次快照，不修改输入工具结果。"""
    updated = []
    by_chunk: dict[int, Citation] = {}
    for run in tool_runs:
        if run.name != "query_faq" or not run.ok:
            updated.append(run)
            continue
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
    return updated, list(by_chunk.values())
