"""校验评测集；加 --check-knowledge 时只读 PostgreSQL 核对章节与答案要点。"""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / 'tests/data/rag_questions.jsonl'
CATEGORIES = {'policy', 'product_model', 'colloquial', 'multi_source', 'unanswerable'}


def validate(rows: list[dict]) -> list[str]:
    errors = []
    if not rows:
        return ['评测集不能为空']
    for field in ('case_id', 'question'):
        values = [r[field].strip() for r in rows]
        if any(not v for v in values) or len(set(values)) != len(values):
            errors.append(f'{field} 存在空值或重复')
    for row in rows:
        label = row['case_id']
        groups, points = row['reference_sections'], row['answer_points']
        if row['category'] not in CATEGORIES:
            errors.append(f'{label}: 未知分类')
        if type(row['should_refuse']) is not bool:
            errors.append(f'{label}: should_refuse 必须是布尔值')
        if row['should_refuse'] != (row['category'] == 'unanswerable'):
            errors.append(f'{label}: 分类与拒答标注冲突')
        if row['should_refuse']:
            if groups or points:
                errors.append(f'{label}: 库外题不应标注标准证据')
        elif not groups or any(not g for g in groups) or not points:
            errors.append(f'{label}: 缺少证据组或答案要点')
        if any(not isinstance(g, list) or any(not isinstance(p, str) or not p.strip() for p in g) for g in groups):
            errors.append(f'{label}: 章节必须为非空路径组成的分组列表')
        if any(not isinstance(p, str) or not p.strip() for p in points):
            errors.append(f'{label}: 答案要点必须为非空字符串')
    return errors


async def check_knowledge(rows: list[dict]) -> list[str]:
    from sqlalchemy import select
    from app.db.models import KnowledgeChunk
    from app.db.session import get_session, engine
    try:
        async with get_session() as session:
            chunks = (await session.execute(select(KnowledgeChunk).where(
                KnowledgeChunk.vectorize_status == 'done'))).scalars().all()
            by_path = {}
            for chunk in chunks:
                by_path.setdefault(chunk.section_path or '', []).append(f'{chunk.questions}\n{chunk.answer}')
        errors = []
        normalize = lambda text: ''.join(text.split())
        for row in rows:
            evidence = []
            for group in row['reference_sections']:
                for path in group:
                    if path not in by_path:
                        errors.append(f'{row["case_id"]}: 章节不存在: {path}')
                    evidence.extend(by_path.get(path, []))
            text = normalize('\n'.join(evidence))
            for point in row['answer_points']:
                if normalize(point) not in text:
                    errors.append(f'{row["case_id"]}: 原文未包含答案要点: {point}')
        return errors
    finally:
        await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-knowledge', action='store_true')
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    errors = validate(rows)
    if args.check_knowledge and not errors:
        errors += asyncio.run(check_knowledge(rows))
    print(f'{len(rows)} 题: {dict(Counter(r["category"] for r in rows))}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print('校验通过' + ('；章节及答案要点与当前知识库一致' if args.check_knowledge else ''))
    print('注意：字符串核对不能证明库外题一定不可答，或预期证据完整，仍需人工审阅。')


if __name__ == '__main__':
    main()
