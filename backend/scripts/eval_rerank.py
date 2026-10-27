"""只读校准：python -m scripts.eval_rerank；分开报告调参与留出样例。"""
import asyncio
import json
from pathlib import Path

from app.core import embeddings, reranker
from app.knowledge_base import retrieval, milvus_client


async def main():
    root = Path(__file__).resolve().parents[1]
    samples = json.loads((root / 'tests/data/retrieval_samples.json').read_text())
    samples += [
        {'question': 'MH-LP100适合多重的猫？', 'expected_paths': ['商品规格手册 / 智能猫砂盆 Pro(型号 MH-LP100)']},
        {'question': 'mh-lp50能用App吗？', 'expected_paths': ['商品规格手册 / 智能猫砂盆 Lite(型号 MH-LP50)']},
        {'question': 'MH-HP20有哪几档温度？', 'expected_paths': ['商品规格手册 / 大号三档加热垫(型号 MH-HP20)']},
        {'question': 'MH-LP999的猫砂容量是多少？', 'expected_paths': []},
    ]
    rows = []
    try:
        for i, sample in enumerate(samples):
            candidates = await retrieval._recall_candidates(sample['question'])
            ranked = await reranker.rerank(sample['question'], [milvus_client.build_search_text(
                c['category'], c['questions'], c['answer']) for c in candidates]) if candidates else []
            refs = [{'id': candidates[r['index']]['id'], 'path': candidates[r['index']]['section_path'],
                     'score': r['relevance_score']} for r in ranked]
            row = {**sample, 'split': 'holdout' if i % 3 == 1 else 'calibration', 'results': refs}
            rows.append(row)
            print(sample['question'], refs[0] if refs else [], flush=True)
    finally:
        await embeddings.close_client()
    summaries = []
    for split in ('calibration', 'holdout'):
        group = [r for r in rows if r['split'] == split]
        for threshold in (.1, .3, .5, .7, .8, .9):
            accepted = lambda r: bool(r['results']) and r['results'][0]['score'] >= threshold
            summaries.append(dict(split=split, threshold=threshold,
                false_reject=sum(bool(r['expected_paths']) and not accepted(r) for r in group),
                false_accept=sum(not r['expected_paths'] and accepted(r) for r in group),
                hit=sum(bool(r['expected_paths']) and accepted(r) and any(
                    ref['path'] in r['expected_paths'] for ref in r['results']) for r in group)))
    output = root.parent / 'docs/evaluation/rerank-evaluation.json'
    output.write_text(json.dumps({'summary': summaries, 'samples': rows}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == '__main__':
    asyncio.run(main())
