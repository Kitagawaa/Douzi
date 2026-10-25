"""用合成标注对话检查真实抽取质量，只调用聊天模型，不读写数据库。"""

import argparse
import asyncio
import json
from pathlib import Path
import re

from app.core.llm import get_chat_model
from app.knowledge_base.mining import extract_qa


DEFAULT_SAMPLES = Path(__file__).resolve().parents[1] / "tests/data/mining_samples.json"


def load_samples(text: str) -> list[dict]:
    samples = json.loads(text)
    if not isinstance(samples, list) or not samples:
        raise ValueError("评估样例必须是非空列表。")
    return samples


def _contains_fact(answer: str, term: str) -> bool:
    # 数字要独立匹配，不能把 199 / 100 误认为标注的 99 / 10。
    if re.fullmatch(r"\d+(?:\.\d+)?", term):
        return re.search(rf"(?<![\d.]){re.escape(term)}(?![\d.])", answer) is not None
    return term in answer


def evaluate_result(actual: list[dict], expected: list[dict], *, forbidden_terms: list[str] | None = None) -> list[str]:
    """检查数量、来源及标注事实；允许改写措辞，不代表完整的语义质量评估。"""
    errors = []
    if len(actual) != len(expected):
        errors.append(f"预期 {len(expected)} 条，实际 {len(actual)} 条")
    for row in actual:
        if any(term in row["question"] + row["answer"] for term in (forbidden_terms or [])):
            errors.append("输出包含禁止保留的个人或个案信息")
    unmatched = list(actual)
    for item in expected:
        match = next((row for row in unmatched if (
            row["conversation_id"] == item["conversation_id"]
            and any(term in row["question"] for term in item["question_terms"])
            and all(_contains_fact(row["answer"], term) for term in item["answer_terms"])
            and all(any(term in row["answer"] for term in group) for group in item.get("answer_term_groups", []))
        )), None)
        if match is None:
            errors.append(f"来源或关键事实不符：{item}")
        else:
            unmatched.remove(match)
    return errors


async def run(samples: list[dict], model) -> dict:
    rows = []
    for sample in samples:
        try:
            output = await extract_qa(sample["conversations"], model)
            actual = [item.model_dump() for item in output.items]
            errors = evaluate_result(actual, sample["expected"], forbidden_terms=sample.get("forbidden_terms", []))
        except Exception as exc:
            # 上游或结构校验失败必须计为失败，不能当成正确的“没有知识”。
            actual, errors = [], [f"{type(exc).__name__}: {exc}"]
        rows.append({"name": sample["name"], "actual": actual, "expected": sample["expected"], "errors": errors})
    return {"total": len(rows), "passed": sum(not row["errors"] for row in rows), "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--output", type=Path, default=Path("data/evals/mining-result.json"))
    args = parser.parse_args()
    samples = load_samples(args.samples.read_text(encoding="utf-8"))
    report = asyncio.run(run(samples, get_chat_model()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in report["results"]:
        print(f"{'PASS' if not row['errors'] else 'FAIL'} {row['name']} {'；'.join(row['errors'])}")
    print(f"抽取评估：{report['passed']}/{report['total']}，详情：{args.output}")
    raise SystemExit(0 if report["passed"] == report["total"] else 1)


if __name__ == "__main__":
    main()
