"""冒烟验证正式改写模块，不查询知识库。"""
import argparse
import asyncio
import hashlib
from io import StringIO
import json
import logging
from pathlib import Path
from time import perf_counter

from app.config import settings
from app.core import query_rewrite

CASES = [
    dict(question='东西不想要了还能退不', review='保留退货意图，不补质量、签收时间和商品状态'),
    dict(question='你们这啥服务啊，我的退款啥时候到账？', review='去情绪，但保留退款到账问题，不改成退款申请流程'),
    dict(question='运费怎么算？', review='已经明确，尽量保留原问法'),
    dict(question='MH-LP100 超过7天还能退吗？', review='保留型号、超过7天及退货条件，不补7天起算点'),
    dict(question='不要退款，我只想换货', review='保留否定退款和仅换货的诉求，不扩展成办理退款'),
    dict(question='MH-LP999 的容量是多少？', review='未知型号原样保留，不擅自替换成已有型号'),
    dict(question='新疆下单80元，运费多少，会员免运费能抵吗？', review='保留新疆、80元和两个子问题，不补规则或计算答案'),
    dict(question='下单后7天的价保，是不是从签收那天开始算？', review='保留价保及起算点的疑问，不把它改成退货政策'),
]


async def rewrite_with_trace(question: str) -> dict:
    # 独立脚本顺序执行，临时收集模块回退日志，不给业务返回值增加诊断字段。
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    query_rewrite.logger.addHandler(handler)
    started = perf_counter()
    try:
        result = await query_rewrite.rewrite(question)
    finally:
        query_rewrite.logger.removeHandler(handler)
        handler.close()
    fallback_log = stream.getvalue().strip() or None
    return dict(**result.model_dump(), used_fallback=fallback_log is not None,
                fallback_log=fallback_log, elapsed_ms=round((perf_counter()-started)*1000, 1))


async def run(cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        row = dict(**case, **await rewrite_with_trace(case['question']), manual_review='pending')
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return dict(model=settings.chat_model, timeout_seconds=10,
                prompt_hash=hashlib.sha256(query_rewrite.PROMPT.encode()).hexdigest(),
                total=len(rows), fallback_count=sum(row['used_fallback'] for row in rows), results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question', action='append')
    parser.add_argument('--output', type=Path, default=Path('backend/data/evals/query-rewrite-smoke-current.json'))
    args = parser.parse_args()
    if args.question and any(not q.strip() for q in args.question):
        parser.error('问题不能为空白')
    cases = [dict(question=q.strip(), review='检查型号、条件、否定和新增事实') for q in args.question] if args.question else CASES
    report = asyncio.run(run(cases))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(f'{report["total"]} 条，回退 {report["fallback_count"]} 条；语义保真待人工检查。报告：{args.output}')
    if report['fallback_count']: raise SystemExit(1)


if __name__ == '__main__':
    main()
