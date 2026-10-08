"""真实检索 eval：固定样例测召回与候选阈值，只调用 Embedding，不写库。"""

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.config import settings
from app.core import embeddings
from app.knowledge_base import retrieval


DEFAULT_SAMPLES = Path(__file__).resolve().parents[1] / "tests/data/retrieval_samples.json"


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1)
    # 空列表表示无相关知识；章节路径避免依赖重新入库后变化的 ID。
    expected_paths: list[str]


def load_samples(text: str) -> list[dict]:
    samples = TypeAdapter(list[Sample]).validate_json(text)
    if not samples:
        raise ValueError("评估样例不能为空。")
    return [sample.model_dump() for sample in samples]


def summarize(rows: list[dict], threshold: float) -> dict:
    """统计期望块命中和无关问题放行；等于阈值的结果保留。"""
    positive = hit = negative = false_accept = retained = relevant = 0
    for row in rows:
        refs = [ref for ref in row["references"] if ref["score"] >= threshold]
        matches = sum(ref["section_path"] in row["expected_paths"] for ref in refs)
        retained += len(refs)
        relevant += matches
        if row["expected_paths"]:
            positive += 1
            hit += bool(matches)
        else:
            negative += 1
            false_accept += bool(refs)
    return {
        "threshold": threshold, "positive_cases": positive, "hit_cases": hit,
        "missed_cases": positive - hit, "negative_cases": negative,
        "false_accept_cases": false_accept, "retained_chunks": retained,
        "relevant_chunks": relevant,
    }


async def run(samples: list[dict], top_k: int, thresholds: list[float]) -> dict:
    rows = []
    try:
        for sample in samples:
            # 显式关闭线上最低分过滤，同一批原始结果可比较多个阈值。
            refs = await retrieval.search_knowledge(sample["question"], top_k, min_score=-1)
            rows.append({**sample, "references": refs})
    finally:
        await embeddings.close_client()
    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "embed_model": settings.embed_model, "dimensions": settings.embed_dimensions,
        "metric": "COSINE", "top_k": top_k,
        "configured_min_score": settings.retrieval_min_score,
        "summary": [summarize(rows, threshold) for threshold in thresholds],
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--top-k", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--thresholds", type=float, nargs="+", default=[-1, .4, .45, .5, .55, .57, .6, .65, .7, .75, .8])
    parser.add_argument("--output", type=Path, default=Path("data/evals/retrieval-result.json"))
    args = parser.parse_args()
    if any(not -1 <= threshold <= 1 for threshold in args.thresholds):
        parser.error("COSINE 阈值必须在 -1～1 之间。")
    samples = load_samples(args.samples.read_text(encoding="utf-8"))
    report = asyncio.run(run(samples, args.top_k, args.thresholds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("阈值    相关问题命中    无关问题放行    保留块/标注相关块")
    for item in report["summary"]:
        print(f'{item["threshold"]:5.2f}    {item["hit_cases"]}/{item["positive_cases"]}             '
              f'{item["false_accept_cases"]}/{item["negative_cases"]}             '
              f'{item["retained_chunks"]}/{item["relevant_chunks"]}')
    print(f"逐题分数与原文：{args.output}")


if __name__ == "__main__":
    main()
