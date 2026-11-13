"""回答质量评测：复用检索快照，独立生成与评分，逐阶段保存便于失败重跑。"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path

from langchain_openai import ChatOpenAI

from app.common.config import settings
from app.core import embeddings
from app.knowledge_base import retrieval
from app.tools.builtin.knowledge import query_faq
from scripts import answer_evaluation_prompts as prompts
from scripts.evaluate_rag import STRATEGIES, mean
from scripts.validate_rag_questions import DATASET, validate


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_inputs(dataset: Path, snapshot: Path):
    text = dataset.read_text()
    samples = [json.loads(line) for line in text.splitlines() if line.strip()]
    errors = validate(samples)
    if errors:
        raise ValueError('\n'.join(errors))
    report = json.loads(snapshot.read_text())
    if report.get('configuration', {}).get('dataset_sha256') != hashlib.sha256(text.encode()).hexdigest():
        raise ValueError('检索快照与题库哈希不匹配。')
    if not report.get('complete') or report.get('errors'):
        raise ValueError('检索快照未完整完成。')
    rows = report['results']
    by_id = {row['case_id']: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {s['case_id'] for s in samples}:
        raise ValueError('检索快照题号缺失或重复。')
    for sample in samples:
        row = by_id[sample['case_id']]
        if any(row.get(k) != v for k, v in sample.items()):
            raise ValueError(f'{sample["case_id"]} 的题目标注不匹配。')
        if set(row['strategies']) != set(STRATEGIES):
            raise ValueError('检索快照缺少策略结果。')
        for strategy in STRATEGIES:
            hits = row['strategies'][strategy]['hits']
            if not isinstance(hits, list) or len(hits) > 10:
                raise ValueError('快照必须保存各策略的原始 Top-10 列表。')
            for hit in hits:
                if any(key not in hit for key in ('id', 'questions', 'answer', 'section_path', 'score')):
                    raise ValueError('快照证据字段不完整。')
    return samples, by_id


def prepare_evidence(hits: list[dict], *, arrange=True) -> list[dict]:
    ordered = hits[::2] + hits[1::2][::-1] if arrange else hits
    return [dict(n=i + 1, id=hit.get('id'), section_path=hit.get('section_path'),
                 question=hit.get('questions', hit.get('question', '')), answer=hit['answer'])
            for i, hit in enumerate(ordered)]


def coverage_score(result: prompts.Coverage, points: list[str]) -> float:
    if not points or sorted(p.index for p in result.points) != list(range(len(points))):
        raise ValueError('裁判要点下标缺失、重复或越界。')
    return sum(p.covered for p in result.points) / len(points)


def make_model(name: str) -> ChatOpenAI:
    """创建生成答案或评分用的评估模型。"""
    return ChatOpenAI(api_key=settings.chat_api_key, base_url=settings.chat_base_url,
        model=name, temperature=0, timeout=60, max_retries=0)


async def call_with_retry(factory):
    """外部调用失败时短暂等待，再试一次。"""
    for attempt in range(2):
        try:
            return await asyncio.wait_for(factory(), timeout=60)
        except Exception:
            if attempt:
                raise
            await asyncio.sleep(.5)


class Evaluator:
    def __init__(self, model, judge, metadata: dict | None = None, checkpoint: Path | None = None,
                 *, judge_method: str = 'function_calling'):
        metadata = {} if metadata is None else metadata
        self.model, self.judge, self.metadata = model, judge, metadata
        self.judge_method = judge_method
        self.path = checkpoint
        self.cache = {'metadata': metadata, 'entries': {}, 'tools': {}}
        if checkpoint is not None and checkpoint.exists():
            self.cache = json.loads(checkpoint.read_text())
            if self.cache['metadata'] != metadata:
                raise ValueError('检查点配置或输入已变化，请使用新的输出路径。')

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2)+'\n')
        temporary.replace(self.path)

    async def judge_result(self, schema, system: str, payload: dict):
        chain = self.judge.with_structured_output(schema, method=self.judge_method, stream=False)
        messages = prompts.judge_messages(system, payload)

        async def score():
            result = await chain.ainvoke(messages)
            if result is None:
                raise ValueError('裁判未返回评估结果。')
            return result

        return await call_with_retry(score)

    async def generate_answer(self, question: str, evidence: list[dict]) -> str:
        """用本题检索到的证据生成待评分答案。"""
        response = await call_with_retry(lambda: self.model.ainvoke(prompts.answer_messages(question, evidence)))
        if not isinstance(response.content, str) or not response.content.strip():
            raise ValueError('生成答案为空或不是文本。')
        return response.content

    async def judge_faithfulness(self, question: str, evidence: list[dict], answer: str) -> prompts.Faithfulness:
        """用生成时的同一份证据核对答案中的事实。"""
        return await self.judge_result(prompts.Faithfulness, prompts.FAITH_SYSTEM,
            dict(question=question, evidence=evidence, answer=answer))

    async def evaluate(self, sample: dict, strategy: str, hits: list[dict], *, tool_output=None) -> dict:
        evidence = prepare_evidence(hits, arrange=tool_output is None)
        key = digest([sample, strategy, evidence, tool_output, self.metadata])
        row = self.cache['entries'].setdefault(key, dict(
            **sample, strategy=strategy, evidence=evidence, tool_output=tool_output,
            answer=None, coverage=None, faithfulness=None, refusal=None, errors=[]))
        row['errors'] = []
        if strategy == 'hybrid_rerank':
            row['accepted_by_gate'] = bool(hits) and hits[0]['score'] >= self.metadata.get('threshold', .3)
        stage = 'generation'
        try:
            if row['answer'] is None:
                row['answer'] = await self.generate_answer(sample['question'], evidence)
                self.save()
            if sample['should_refuse']:
                stage = 'refusal'
                if row['refusal'] is None:
                    result = await self.judge_result(prompts.Refusal, prompts.REFUSAL_SYSTEM,
                        dict(question=sample['question'], evidence=evidence, answer=row['answer']))
                    row['refusal'] = result.model_dump()
                    self.save()
            else:
                stage = 'coverage'
                if row['coverage'] is None:
                    result = await self.judge_result(prompts.Coverage, prompts.COVERAGE_SYSTEM,
                        dict(question=sample['question'], answer_points=sample['answer_points'], answer=row['answer']))
                    row['coverage'] = dict(score=coverage_score(result, sample['answer_points']), **result.model_dump())
                    self.save()
                stage = 'faithfulness'
                if strategy == 'hybrid_rerank' and row['faithfulness'] is None:
                    result = await self.judge_faithfulness(sample['question'], evidence, row['answer'])
                    row['faithfulness'] = result.model_dump()
                    self.save()
        except Exception as exc:
            row['errors'].append(dict(stage=stage, type=type(exc).__name__))
        self.save()
        return row

    async def absent(self, sample: dict) -> dict:
        key = digest([sample, self.metadata])
        try:
            # 工具成功结果也保存；裁判失败重跑时不能悄悄换一份证据。
            if key not in self.cache['tools']:
                self.cache['tools'][key] = await call_with_retry(lambda: query_faq.ainvoke({'keyword': sample['question']}))
                self.save()
            output = self.cache['tools'][key]
            if not isinstance(output.get('hits'), list):
                raise ValueError('知识工具结果格式错误。')
        except Exception as exc:
            return dict(**sample, strategy='online', evidence=[], tool_output=None, answer=None,
                        coverage=None, faithfulness=None, refusal=None,
                        errors=[dict(stage='tool', type=type(exc).__name__)])
        return await self.evaluate(sample, 'online', output['hits'], tool_output=output)


def summarize(rows: list[dict]) -> dict:
    coverage = {}
    for strategy in STRATEGIES:
        group = [r for r in rows if r['strategy'] == strategy]
        coverage[strategy] = {}
        for category in ['overall', *sorted({r['category'] for r in group})]:
            items = group if category == 'overall' else [r for r in group if r['category'] == category]
            scores = [r['coverage']['score'] for r in items if r['coverage'] is not None]
            coverage[strategy][category] = dict(score=mean(scores), evaluated=len(scores), requested=len(items))
    ranked = [r for r in rows if r['strategy'] == 'hybrid_rerank']
    faithful = [r['faithfulness']['faithful'] for r in ranked if r['faithfulness'] is not None]
    absent = [r for r in rows if r['should_refuse']]
    tool = [not r['tool_output']['hits'] for r in absent if r['tool_output'] is not None]
    refusal = [r['refusal']['correct_refusal'] for r in absent if r['refusal'] is not None]
    gates = {}
    for accepted in (True, False):
        group = [r for r in ranked if r.get('accepted_by_gate') is accepted]
        gates['accepted' if accepted else 'blocked'] = dict(count=len(group),
            raw_answer_coverage=mean([r['coverage']['score'] for r in group if r['coverage'] is not None]))
    faith_by_category = {}
    for category in sorted({r['category'] for r in ranked}):
        group = [r for r in ranked if r['category'] == category]
        values = [r['faithfulness']['faithful'] for r in group if r['faithfulness'] is not None]
        faith_by_category[category] = dict(score=mean(values), evaluated=len(values), requested=len(group))
    return dict(coverage=coverage, faithfulness_by_category=faith_by_category, faithfulness=dict(score=mean(faithful), evaluated=len(faithful), requested=len(ranked)),
        tool_refusal=dict(score=mean(tool), evaluated=len(tool), requested=len(absent)),
        answer_refusal=dict(score=mean(refusal), evaluated=len(refusal), requested=len(absent)),
        gate_groups=gates, failed_jobs=sum(bool(r['errors']) for r in rows))


def markdown(report: dict) -> str:
    fmt = lambda value: '—' if value is None else f'{value:.3f}'
    s = report['summary']
    lines = ['# 回答质量评测', '', f'作业 {len(report["results"])} 份，失败 {s["failed_jobs"]} 份。', '',
        '| 策略 | 分类 | 答案覆盖度 | 已评/计划 |', '|---|---|---|---|']
    for strategy, categories in s['coverage'].items():
        for category, value in categories.items():
            lines.append(f'| {strategy} | {category} | {fmt(value["score"])} | {value["evaluated"]}/{value["requested"]} |')
    for key, label in [('faithfulness', '精排答案忠实度'), ('tool_refusal', '库外工具拒绝率'), ('answer_refusal', '库外答案正确拒答率')]:
        item = s[key]
        lines += ['', f'{label}：{fmt(item["score"])}（{item["evaluated"]}/{item["requested"]} 已评）。']
    lines += ['', f'门槛分组：{json.dumps(s["gate_groups"], ensure_ascii=False)}', '',
        '四策略答案使用原始证据，门槛分组中的答案也是假设放行时生成，不能当作被拒题的线上实际回答。',
        '裁判输出属于辅助评分，失败未计入均分；生成模型与裁判模型是否相同见 JSON 元数据。', '', '## 待复核案例', '']
    for row in report['results']:
        reasons = []
        if row['errors']: reasons.append('调用失败')
        if row['coverage'] is not None and row['coverage']['score'] < 1: reasons.append('要点未覆盖完整')
        if row['faithfulness'] is not None and not row['faithfulness']['faithful']: reasons.append('存在无据主张')
        if row['refusal'] is not None and not row['refusal']['correct_refusal']: reasons.append('未正确拒答')
        if row.get('accepted_by_gate') is False: reasons.append('门槛拦住可答题')
        if reasons: lines.append(f'- {row["case_id"]} / {row["strategy"]}：{", ".join(reasons)}。')
    return '\n'.join(lines)+'\n'


async def run(samples, snapshot, evaluator, *, concurrency=2, output: Path):
    semaphore = asyncio.Semaphore(concurrency)
    rows = []
    tasks = [(s, 'online') if s['should_refuse'] else (s, strategy)
             for s in samples for strategy in (['online'] if s['should_refuse'] else STRATEGIES)]
    async def work(sample, strategy):
        async with semaphore:
            if sample['should_refuse']:
                row = await evaluator.absent(sample)
            else:
                row = await evaluator.evaluate(sample, strategy, snapshot[sample['case_id']]['strategies'][strategy]['hits'])
            rows.append(row)
            report = dict(metadata=evaluator.metadata, summary=summarize(rows), results=rows)
            output.parent.mkdir(parents=True, exist_ok=True)
            temp = output.with_suffix('.tmp')
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
            temp.replace(output)
            print(f'{len(rows)}/{len(tasks)} {sample["case_id"]}/{strategy}', flush=True)
    try:
        await asyncio.gather(*(work(s, strategy) for s, strategy in tasks))
    finally:
        await embeddings.close_client()
    order = {(s['case_id'], strategy): i for i, (s, strategy) in enumerate(tasks)}
    rows.sort(key=lambda r: order[(r['case_id'], r['strategy'])])
    report = dict(metadata=evaluator.metadata, complete=not any(r['errors'] for r in rows), summary=summarize(rows), results=rows)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    output.with_suffix('.md').write_text(markdown(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-category', type=int, default=60)
    parser.add_argument('--concurrency', type=int, default=2)
    parser.add_argument('--judge-model', default=settings.chat_model)
    parser.add_argument('--snapshot', type=Path, default=Path('backend/data/evals/rag-comparison.json'))
    parser.add_argument('--output', type=Path, default=Path('backend/data/evals/answer-quality.json'))
    args = parser.parse_args()
    if args.per_category < 1 or args.concurrency < 1: parser.error('数量和并发必须为正整数')
    samples, snapshot = load_inputs(DATASET, args.snapshot)
    counts, selected = Counter(), []
    for sample in samples:
        counts[sample['category']] += 1
        if counts[sample['category']] <= args.per_category: selected.append(sample)
    metadata = dict(dataset_hash=digest(samples), snapshot_hash=digest(snapshot),
        model=settings.chat_model, judge_model=args.judge_model, same_model=settings.chat_model == args.judge_model,
        base_url=settings.chat_base_url, generation_temperature=0, judge_temperature=0,
        threshold=retrieval.RERANK_MIN_SCORE,
        prompt_hash=hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest(),
        retrieval_configuration={**{key: getattr(settings, key) for key in
            ('embed_model', 'embed_dimensions', 'rerank_model')},
            'retrieval_recall_k': retrieval.RECALL_K, 'retrieval_fusion_k': retrieval.FUSION_K,
            'retrieval_rrf_k': retrieval.RRF_K})
    model = make_model(settings.chat_model)
    judge = make_model(args.judge_model)
    evaluator = Evaluator(model, judge, metadata, args.output.with_suffix('.checkpoint.json'))
    report = asyncio.run(run(selected, snapshot, evaluator, concurrency=args.concurrency, output=args.output))
    print(f'报告：{args.output}')
    if not report['complete']: raise SystemExit(1)


if __name__ == '__main__':
    main()
