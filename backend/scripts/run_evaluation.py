"""用固定题库跑一轮知识问答评估，完整跑完才保存分数。"""

import argparse
import asyncio
import json
from statistics import mean

from app.common.config import settings
from app.core import embeddings
from app.db.models import EvalRun
from app.db.session import engine, get_session
from app.knowledge_base import retrieval
from scripts.evaluate_answers import Evaluator, call_with_retry, make_model, prepare_evidence
from scripts.evaluate_rag import TOP_K, measure
from scripts.validate_rag_questions import DATASET, validate


async def run_round(samples: list[dict], evaluator: Evaluator, triggered_by: str, *, concurrency: int = 4) -> EvalRun:
    """每道题检索一次，复用精排证据评分，最后统一写入轮次结果。"""
    if not any(not sample["should_refuse"] for sample in samples):
        raise ValueError("题库至少需要一道可答题。")
    semaphore = asyncio.Semaphore(concurrency)
    processed = 0

    async def score(sample: dict) -> dict | None:
        nonlocal processed
        async with semaphore:
            question = sample["question"]
            stage = "检索"
            try:
                result = await call_with_retry(lambda: retrieval.search_knowledge_result(question, top_k=TOP_K))
                if sample["should_refuse"]:
                    return None
                # 保持原评估口径，取门槛过滤前的精排结果。
                hits = result.retrieved_chunks
                scores = measure(sample, hits)
                evidence = prepare_evidence(hits)
                stage = "生成"
                answer = await evaluator.generate_answer(question, evidence)
                stage = "忠实度"
                verdict = await evaluator.judge_faithfulness(question, evidence, answer)
                return {**scores, "faithfulness": float(verdict.faithful)}
            except Exception as exc:
                raise RuntimeError(f'{sample["case_id"]} {stage} ({type(exc).__name__})') from exc
            finally:
                processed += 1
                if processed % 50 == 0:
                    print(f"已处理 {processed}/{len(samples)} 题", flush=True)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(score(sample)) for sample in samples]
    except* RuntimeError as failures:
        raise RuntimeError("评估失败题号：" + "、".join(map(str, failures.exceptions))) from None

    scores = [result for task in tasks if (result := task.result()) is not None]
    metrics = {name: mean(row[name] for row in scores)
               for name in ("recall_at_5", "recall_at_10", "mrr", "faithfulness")}
    run = EvalRun(triggered_by=triggered_by, dataset_size=len(samples), metrics=metrics)
    async with get_session() as session:
        session.add(run)
    return run


async def run(triggered_by: str, concurrency: int) -> None:
    """载入固定题库、启动一轮评估并释放外部连接。"""
    samples = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    errors = validate(samples)
    if errors:
        raise ValueError("\n".join(errors))
    model = make_model(settings.chat_model)
    try:
        print(f"开始评估 {len(samples)} 题 · {triggered_by} · 并发 {concurrency}", flush=True)
        # 当前模型以 JSON Schema 返回裁判结果。
        evaluator = Evaluator(model, model, judge_method="json_schema")
        completed = await run_round(samples, evaluator, triggered_by, concurrency=concurrency)
        print(f"评估 #{completed.id} · {completed.triggered_by} · {completed.dataset_size} 题")
        print(json.dumps(completed.metrics, ensure_ascii=False))
    finally:
        await model.root_async_client.close()
        await embeddings.close_client()
        await engine.dispose()


def main() -> None:
    """定时任务和手动验收共用这个命令。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triggered-by", choices=("定时", "手动"), default="手动")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency 必须大于 0")
    try:
        asyncio.run(run(args.triggered_by, args.concurrency))
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
