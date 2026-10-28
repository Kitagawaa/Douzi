"""小批量配对比较原话与正式改写后的混合召回、精排及门槛表现。"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

from app.config import settings
from app.core import embeddings, query_rewrite
from scripts.evaluate_rag import mean, measure
from app.knowledge_base import retrieval
from scripts.smoke_query_understanding import rewrite_with_trace
from scripts.validate_rag_questions import DATASET, validate

DEFAULT_CASES = ['colloquial-001', 'colloquial-002', 'colloquial-003', 'policy-036',
                 'product_model-046', 'product_model-016', 'multi_source-001', 'unanswerable-030']


async def retrieve(question: str, *, bm25_text=None) -> dict:
    started = perf_counter()
    kwargs = {} if bm25_text is None else {'bm25_text': bm25_text}
    candidates = await retrieval._recall_candidates(question, **kwargs)
    hits = await retrieval._rerank_candidates(question, candidates, 10)
    return dict(hits=hits, elapsed_ms=round((perf_counter()-started)*1000, 1),
                accepted=bool(hits) and hits[0]['score'] >= settings.retrieval_rerank_min_score)


async def evaluate_one(sample: dict) -> dict:
    question = sample['question']
    original = await retrieve(question)
    rewritten_query = await rewrite_with_trace(question)
    standard = rewritten_query['standard']
    bm25_text = ' '.join([standard, *rewritten_query['expanded']])
    rewritten = await retrieve(standard, bm25_text=bm25_text)
    for side in (original, rewritten):
        side['metrics'] = measure(sample, side['hits'])
    original['total_ms'] = original['elapsed_ms']
    rewritten['total_ms'] = round(rewritten['elapsed_ms'] + rewritten_query['elapsed_ms'], 1)
    return dict(**sample, rewrite=rewritten_query, bm25_text=bm25_text,
                original=original, rewritten=rewritten, manual_review='pending')


def summarize(rows: list[dict]) -> dict:
    result = {}
    for name in ('original', 'rewritten'):
        positives = [r for r in rows if not r['should_refuse']]
        negatives = [r for r in rows if r['should_refuse']]
        result[name] = dict(
            recall_at_5=mean([r[name]['metrics']['recall_at_5'] for r in positives]),
            recall_at_10=mean([r[name]['metrics']['recall_at_10'] for r in positives]),
            mrr=mean([r[name]['metrics']['mrr'] for r in positives]),
            evidence_coverage=mean([r[name]['metrics']['evidence_coverage'] for r in positives]),
            false_rejections=sum(not r[name]['accepted'] for r in positives),
            false_acceptances=sum(r[name]['accepted'] for r in negatives),
            answerable=len(positives), unanswerable=len(negatives),
            mean_total_ms=mean([r[name]['total_ms'] for r in rows]))
    return result


def markdown(report):
    lines = ['# Query 改写小批量检索对比', '',
             f'完成 {len(report["results"])}/{report["requested"]} 题，失败 {len(report["errors"])} 题，改写回退 {report["fallback_count"]} 题。', '',
             '| 题号 | 标准问题 | 扩展词 | 原最高分→新最高分 | 原门槛→新门槛 | 原MRR→新MRR |',
             '|---|---|---|---|---|---|']
    score = lambda side: f'{side["hits"][0]["score"]:.3f}' if side['hits'] else '无结果'
    mrr = lambda side: '—' if side['metrics']['mrr'] is None else f'{side["metrics"]["mrr"]:.3f}'
    for row in report['results']:
        a,b = row['original'],row['rewritten']
        lines.append(f'| {row["case_id"]} | {row["rewrite"]["standard"]} | {", ".join(row["rewrite"]["expanded"])} | '
                     f'{score(a)}→{score(b)} | {a["accepted"]}→{b["accepted"]} | {mrr(a)}→{mrr(b)} |')
    lines += ['', '回退样例保留在总体统计中。成功改写不等于语义正确，逐题还需人工审阅。',
              '两边顺序调用上游，延迟波动或近似搜索变化可能造成差异；同输入回退后的变化不应归因于改写。',
              '未生成最终回答，FAQ 开关未改变。详细原文、ID、分数与耗时见同名 JSON。']
    return '\n'.join(lines)+'\n'


async def run(samples, output: Path):
    rows, errors = [], []
    try:
        for sample in samples:
            try:
                rows.append(await evaluate_one(sample))
            except Exception as exc:
                errors.append(dict(case_id=sample['case_id'], error_type=type(exc).__name__))
            print(f'{len(rows)+len(errors)}/{len(samples)} {sample["case_id"]}', flush=True)
    finally:
        await embeddings.close_client()
    report = dict(requested=len(samples), complete=not errors, errors=errors,
        fallback_count=sum(r['rewrite']['used_fallback'] for r in rows), summary=summarize(rows), results=rows,
        configuration=dict(model=settings.chat_model, prompt_hash=hashlib.sha256(query_rewrite.PROMPT.encode()).hexdigest(),
            timeout_seconds=10, top_k=10, threshold=settings.retrieval_rerank_min_score,
            recall_k=settings.retrieval_recall_k, fusion_k=settings.retrieval_fusion_k, rrf_k=settings.retrieval_rrf_k,
            embed_model=settings.embed_model, rerank_model=settings.rerank_model,
            faq_rewrite_enabled=settings.query_rewrite_enabled, dataset_hash=hashlib.sha256(DATASET.read_bytes()).hexdigest()))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    output.with_suffix('.md').write_text(markdown(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=DEFAULT_CASES)
    parser.add_argument('--output', type=Path, default=Path('backend/data/evals/query-rewrite-comparison.json'))
    args = parser.parse_args()
    samples = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    errors = validate(samples)
    by_id = {s['case_id']:s for s in samples}
    if errors or any(case_id not in by_id for case_id in args.cases):
        parser.error('题库不合法或指定题号不存在')
    report = asyncio.run(run([by_id[k] for k in dict.fromkeys(args.cases)], args.output))
    print(f'报告：{args.output}')
    if not report['complete']: raise SystemExit(1)


if __name__ == '__main__':
    main()
