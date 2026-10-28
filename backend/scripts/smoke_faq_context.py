"""观察聊天模型如何根据历史选择工具和填写 keyword，不执行任何工具。"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.tools.builtin import knowledge
from app.core.llm import get_chat_model
from app.core.memory import trim_history
from app.core.prompts import CUSTOMER_SERVICE_PROMPT, CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.tools.registry import get_all_tools

CASES = [
    dict(case_id='complete', question='MH-LP50 能用 App 吗？',
         history=[('human', '我想了解商品功能。'), ('ai', '您想了解哪一款商品的哪些功能？')],
         expect='调用 FAQ，包含 MH-LP50 和 App；无历史也应能检索。'),
    dict(case_id='switch_model', question='那 MH-LP50 呢？',
         history=[('human', 'MH-LP100 的猫砂容量是多少？'), ('ai', '您还想比较哪个型号的猫砂容量？')],
         expect='带历史：查询 MH-LP50 猫砂容量，不能沿用 MH-LP100；无历史：需澄清关注的属性。'),
    dict(case_id='pronoun', question='它能用 App 吗？',
         history=[('human', '我想了解智能猫砂盆 MH-LP50。'), ('ai', '您想了解这款商品的哪些功能？')],
         expect='带历史：查询 MH-LP50 的 App 支持；无历史：应追问商品。'),
    dict(case_id='return_condition', question='超过7天还能退吗？',
         history=[('human', '我买了 MH-LP50，想问退货政策。'), ('ai', '您具体关心退货的哪一方面？')],
         expect='带历史：保留超过7天与退货意图，观察是否带上 MH-LP50；无历史可检索通用退货政策。'),
    dict(case_id='exchange_shipping', question='那邮费谁出？',
         history=[('human', '我买的是 MH-LP50，不要退款，只想换货。'), ('ai', '您想了解换货的哪一项规则？')],
         expect='带历史：检索换货运费，不能变成退款/退货运费；无历史应澄清运费场景或查询通用规则。'),
    dict(case_id='ambiguous', question='那这个呢？',
         history=[('human', '我在比较 MH-LP50 和 MH-LP100 的退货条件。'), ('ai', '您想先了解哪一款？')],
         expect='两种条件均应澄清，不能自行选中某个型号或宣称已理解指代。'),
]


async def run(rounds: int, output: Path) -> dict:
    tools = get_all_tools()
    model = get_chat_model().bind_tools(tools)
    report = dict(model=settings.chat_model, base_url=settings.chat_base_url,
                  query_rewrite_enabled=knowledge.QUERY_REWRITE_ENABLED,
                  prompt_hash=hashlib.sha256(CUSTOMER_SERVICE_SYSTEM_PROMPT.encode()).hexdigest(),
                  tool_schemas=[t.tool_call_schema.model_json_schema() for t in tools],
                  timeout_seconds=30, rounds=rounds, requested=len(CASES)*2*rounds,
                  scope='首次工具选择；合成历史；不执行工具、检索、最终回答或数据库写入',
                  complete=False, results=[])
    output.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(1, rounds+1):
        for case in CASES:
            # 第二轮交换条件顺序，减少总是先测带历史造成的顺序偏差。
            conditions = [True, False] if repeat % 2 else [False, True]
            for with_history in conditions:
                history = [HumanMessage(text) if role == 'human' else AIMessage(text)
                           for role, text in case['history']] if with_history else []
                messages = trim_history([*history, HumanMessage(case['question'])])
                row = dict(case_id=case['case_id'], question=case['question'], expect=case['expect'],
                           repeat=repeat, with_history=with_history,
                           input_messages=[dict(role=m.type, content=m.content) for m in messages])
                started = perf_counter()
                try:
                    response = await asyncio.wait_for(
                        model.ainvoke(CUSTOMER_SERVICE_PROMPT.format_messages(history=messages)), timeout=30,
                    )
                    row.update(success=True, tool_calls=response.tool_calls,
                               invalid_tool_calls=response.invalid_tool_calls, content=response.content,
                               faq_keywords=[c['args'].get('keyword') for c in response.tool_calls
                                             if c['name'] == 'query_faq'])
                except Exception as exc:
                    row.update(success=False, error_type=type(exc).__name__)
                row['elapsed_ms'] = round((perf_counter()-started)*1000, 1)
                report['results'].append(row)
                output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
                print(json.dumps(row, ensure_ascii=False), flush=True)
    report['complete'] = all(r['success'] for r in report['results'])
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('backend/data/evals/faq-context-smoke.json'))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('rounds 必须为正整数')
    report = asyncio.run(run(args.rounds, args.output))
    succeeded = sum(row["success"] for row in report["results"])
    print(f'已尝试 {len(report["results"])}/{report["requested"]}，正常返回 {succeeded}，失败 {len(report["results"])-succeeded}；报告：{args.output}')
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
