"""用固定合成题验证问题补全、九类意图、JSON 置信度和固定出口，不执行业务工具。"""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from langchain_core.messages import HumanMessage, AIMessage

from app.common.config import settings
from app.core.llm import get_chat_model
from app.graph.nodes.coref import coref
from app.graph.nodes.classify_intent import INTENT_CLASSIFY_PROMPT, classify_intent
from app.graph.nodes.chitchat_reply import chitchat_reply
from app.graph.nodes.complaint_reply import complaint_reply
from app.graph.routing import route_by_intent
from app.graph.state import initial_turn_state


async def main(output: Path, sample_paths: list[Path] | None = None):
    samples = []
    for path in sample_paths or [Path('backend/tests/data') / name for name in ('intent_samples.json', 'agent_intent_samples.json')]:
        samples.extend(json.loads(path.read_text()))
    model = get_chat_model()
    report = dict(model=settings.chat_model,
                  prompt_hash=hashlib.sha256(str(INTENT_CLASSIFY_PROMPT).encode()).hexdigest(),
                  scope='合成历史→coref→分类→路由；仅执行固定回复，不执行工具、RAG或数据库操作',
                  requested=len(samples), results=[])
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for sample in samples:
            history = [HumanMessage(m['content']) if m['role'] == 'user' else AIMessage(m['content'])
                       for m in sample['history']]
            state = initial_turn_state(user_id='intent-eval', conversation_id=None,
                                       message=sample['message'], history=history)
            state['ticket_requested'] = sample.get('ticket_pending', False)
            row = dict(**sample)
            started = perf_counter()
            try:
                # 先走真实前置节点，避免只评原话而漏掉补全结果的影响。
                state.update(await asyncio.wait_for(coref(state, model=model), 15))
                state.update(await asyncio.wait_for(classify_intent(state, model=model), 45))
                route = route_by_intent(state)
                row.update(resolved_query=state['resolved_query'], intent=state['intent'],
                           confidence=state['intent_confidence'], route=route,
                           ticket_requested=state.get('ticket_requested', False),
                           correct=(state['intent'] == sample['expected_intent'] and
                                    ('expected_ticket_requested' not in sample or state.get('ticket_requested', False) == sample['expected_ticket_requested'])),
                           trace=state['trace'])
                if route in ('chitchat', 'complaint'):
                    reply = chitchat_reply(state) if route == 'chitchat' else complaint_reply(state)
                    row.update(answer=reply['answer'], actions=reply['suggested_actions'])
            except Exception as exc:
                row.update(correct=False, error_type=type(exc).__name__,
                           resolved_query=state['resolved_query'], trace=state['trace'])
            row['elapsed_ms'] = round((perf_counter()-started)*1000)
            report['results'].append(row)
            # 每题落盘，保留错误题，不因失败挑选或自动重跑。
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(json.dumps({k: row.get(k) for k in ('id','expected_intent','intent','confidence','correct','error_type')},
                             ensure_ascii=False), flush=True)
    finally:
        await model.root_async_client.close()
    report['correct'] = sum(r['correct'] for r in report['results'])
    report['errors'] = sum('error_type' in r for r in report['results'])
    report['per_intent'] = dict(Counter(r['expected_intent'] for r in report['results']))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"正确 {report['correct']}/{len(samples)}，运行失败 {report['errors']}；结果：{output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=Path, nargs='+')
    args = parser.parse_args()
    asyncio.run(main(args.output, args.samples))
