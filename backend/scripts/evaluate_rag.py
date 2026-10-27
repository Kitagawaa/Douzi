"""四策略检索评测：共用题库、Top-10，原始排名与在线证据门槛分别报告。"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path

from app.config import settings
from app.core import embeddings
from app.knowledge_base import retrieval
from scripts.validate_rag_questions import DATASET, validate, check_knowledge

STRATEGIES = ('vector', 'bm25', 'hybrid', 'hybrid_rerank')
METRICS = ('recall_at_5', 'recall_at_10', 'mrr', 'evidence_coverage')
TOP_K = 10


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def measure(sample: dict, hits: list[dict]) -> dict:
    """按完整章节路径匹配；多证据组分别计分，库外题不计检索分。"""
    if sample['should_refuse']:
        return dict.fromkeys(METRICS)
    ranks = [next((i + 1 for i, hit in enumerate(hits)
                   if hit['section_path'] in group), 0) for group in sample['reference_sections']]
    normalize = lambda text: ''.join(text.split())
    # 每个要点必须完整出现在某一块知识中，避免跨块拼接产生虚假命中。
    evidence = [normalize(f'{hit["questions"]}\n{hit["answer"]}') for hit in hits]
    return {
        'recall_at_5': mean([int(0 < rank <= 5) for rank in ranks]),
        'recall_at_10': mean([int(0 < rank <= 10) for rank in ranks]),
        'mrr': mean([1 / rank if rank else 0 for rank in ranks]),
        'evidence_coverage': mean([int(any(normalize(p) in text for text in evidence))
                                   for p in sample['answer_points']]),
    }


async def evaluate_one(sample: dict) -> dict:
    question = sample['question']
    # 只检索三次；混合组与精排组共享同一份 Top-50，避免两次召回差异干扰对比。
    results = {}
    for strategy in STRATEGIES[:3]:
        limit = settings.retrieval_fusion_k if strategy == 'hybrid' else TOP_K
        results[strategy] = await retrieval._recall_candidates(question, limit, strategy)
    results['hybrid_rerank'] = await retrieval._rerank_candidates(question, results['hybrid'], TOP_K)
    strategies = {}
    for strategy, candidates in results.items():
        hits = candidates[:TOP_K]
        # 对照组无门槛；只有在线精排链路应用当前最高分门槛。
        accepted = bool(hits) and (strategy != 'hybrid_rerank'
                                  or hits[0]['score'] >= settings.retrieval_rerank_min_score)
        strategies[strategy] = dict(hits=hits, metrics=measure(sample, hits),
                                    gate={'accepted': accepted})
    return {**sample, 'strategies': strategies}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    categories = sorted({r['category'] for r in rows})
    for strategy in STRATEGIES:
        summary[strategy] = {}
        for category in ['overall', *categories]:
            group = rows if category == 'overall' else [r for r in rows if r['category'] == category]
            positives = [r for r in group if not r['should_refuse']]
            negatives = [r for r in group if r['should_refuse']]
            accepted = lambda r: r['strategies'][strategy]['gate']['accepted']
            metrics = {key: mean([r['strategies'][strategy]['metrics'][key] for r in positives])
                       for key in METRICS}
            # 保留分母，服务失败的题不会偷偷成为零分或正确拒答。
            metrics.update(evaluated=len(group), answerable=len(positives), unanswerable=len(negatives),
                false_rejections=sum(not accepted(r) for r in positives),
                false_acceptances=sum(accepted(r) for r in negatives),
                refusal_rate=mean([int(not accepted(r)) for r in negatives]),
                gated_recall_at_10=mean([r['strategies'][strategy]['metrics']['recall_at_10']
                                        if accepted(r) else 0 for r in positives]))
            summary[strategy][category] = metrics
    return summary


async def run(samples: list[dict], concurrency: int = 3) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    rows, errors = [], []
    async def evaluate(sample):
        async with semaphore:
            try:
                rows.append(await evaluate_one(sample))
            except Exception as exc:
                errors.append(dict(case_id=sample['case_id'], category=sample['category'],
                                   error_type=type(exc).__name__))
            print(f'{len(rows) + len(errors)}/{len(samples)} {sample["case_id"]}', flush=True)
    try:
        await asyncio.gather(*(evaluate(sample) for sample in samples))
    finally:
        await embeddings.close_client()
    order = {s['case_id']: i for i, s in enumerate(samples)}
    rows.sort(key=lambda r: order[r['case_id']])
    errors.sort(key=lambda r: order[r['case_id']])
    return dict(requested=len(samples), completed=len(rows),
                complete=not errors, errors=errors, summary=summarize(rows), results=rows)


def markdown(report: dict) -> str:
    fmt = lambda value: '—' if value is None else f'{value:.3f}'
    lines = ['# 四策略检索评测', '',
             f'计划 {report["requested"]} 题，完成 {report["completed"]} 题，失败 {len(report["errors"])} 题。', '',
             '原始检索指标不应用分数门槛；MRR 为 Top-10 内各必需证据组名次倒数的平均。',
             '机械证据覆盖度不等同于答案正确率。门槛统计仅表示检索层放行/拒绝，不代表最终聊天拒答。', '',
             '| 策略 | 分类 | Recall@5 | Recall@10 | MRR | 证据覆盖度 | 误拒/可答 | 误放/库外 |',
             '|---|---|---|---|---|---|---|---|']
    for strategy, categories in report['summary'].items():
        for category, m in categories.items():
            lines.append(f'| {strategy} | {category} | {fmt(m["recall_at_5"])} | '
                         f'{fmt(m["recall_at_10"])} | {fmt(m["mrr"])} | {fmt(m["evidence_coverage"])} | '
                         f'{m["false_rejections"]}/{m["answerable"]} | {m["false_acceptances"]}/{m["unanswerable"]} |')
    lines += ['', '失败题及逐题原文、ID、分数见同名 JSON。未评上的题不计入指标，应结合失败数量阅读。',
              '前三组不设置信度门槛，精排组使用当前门槛；门槛效果不用于证明排序算法优劣。',
              '本报告尚不包含回答生成、答案覆盖度和忠实度评审。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-category', type=int, default=60, help='每类取前 N 题；默认全部')
    parser.add_argument('--concurrency', type=int, default=3)
    parser.add_argument('--output', type=Path, default=Path('backend/data/evals/rag-comparison.json'))
    args = parser.parse_args()
    if args.per_category < 1 or args.concurrency < 1:
        parser.error('样例数量和并发必须为正整数')
    if settings.retrieval_fusion_k < TOP_K:
        parser.error('融合候选数不能小于评测 Top-10')
    text = DATASET.read_text()
    samples = [json.loads(line) for line in text.splitlines() if line.strip()]
    errors = validate(samples) or asyncio.run(check_knowledge(samples))
    if errors:
        raise SystemExit('\n'.join(errors))
    counts = Counter()
    selected = []
    for sample in samples:
        counts[sample['category']] += 1
        if counts[sample['category']] <= args.per_category:
            selected.append(sample)
    report = asyncio.run(run(selected, args.concurrency))
    report['configuration'] = dict(dataset_sha256=hashlib.sha256(text.encode()).hexdigest(),
        per_category=dict(Counter(s['category'] for s in selected)), top_k=TOP_K,
        embed_model=settings.embed_model, rerank_model=settings.rerank_model,
        recall_k=settings.retrieval_recall_k, fusion_k=settings.retrieval_fusion_k,
        rrf_k=settings.retrieval_rrf_k, rerank_min_score=settings.retrieval_rerank_min_score)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    args.output.with_suffix('.md').write_text(markdown(report))
    print(f'报告：{args.output}')
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
