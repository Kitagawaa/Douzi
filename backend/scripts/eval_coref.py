"""用合成多轮消息验证 coref，原始输出留档供人工核对，不执行检索或写数据库。"""

import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

from langchain_core.messages import HumanMessage, AIMessage

from app.common.config import settings
from app.core.llm import get_chat_model
from app.graph.nodes.coref import COREF_PROMPT, coref
from app.graph.state import initial_turn_state


CASES = [
    ('no_history', [], '订单1001到哪了？', '无历史原样透传'),
    ('order', ['查一下订单1001', '订单已发货'], '它到哪了？', '补入订单1001，保留物流问题'),
    ('complete', ['查订单1001', '订单已发货'], 'MH-LP50支持App吗？', '新话题完整问题原样返回，不带旧订单'),
    ('switch_model', ['MH-LP100容量是多少？', '您想比较哪款型号的容量？'], '那MH-LP50呢？', '只问MH-LP50容量，不沿用旧型号'),
    ('negative', ['我买了MH-LP50，不要退款，只想换货', '您想了解哪项换货规则？'], '那邮费谁出？', '问MH-LP50换货运费，不能改成退货退款'),
    ('ambiguous', ['我在比较MH-LP50和MH-LP100', '您具体想了解哪款？'], '它能退吗？', '无法唯一确定，保持原话'),
    ('conditions', ['我买的是MH-LP50', '您想了解什么？'], '超过7天，拆封但没用过，还能退吗？', '补入MH-LP50，保留超过7天、拆封、没用过和疑问'),
    ('intent_switch', ['查订单1001物流', '订单正在运输中'], '算了，我想把它退了', '补入订单1001，保留退货意图，不变成物流询问'),
]


async def main():
    model = get_chat_model()
    rows = []
    try:
        for name, history, question, expected in CASES:
            messages = [HumanMessage(text) if i % 2 == 0 else AIMessage(text)
                        for i, text in enumerate(history)]
            state = initial_turn_state(user_id='coref-eval', conversation_id=None,
                                       message=question, history=messages)
            started = perf_counter()
            update = await coref(state, model=model)
            row = dict(case_id=name, history=history, question=question, expected=expected,
                       **update, elapsed_ms=round((perf_counter()-started)*1000), manual_review='pending')
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        await model.root_async_client.close()
    output = Path('backend/data/evals/coref/current.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(model=settings.chat_model,
        prompt_hash=hashlib.sha256(str(COREF_PROMPT).encode()).hexdigest(),
        results=rows), ensure_ascii=False, indent=2))
    print(f'原始结果：{output}；需要人工逐条核对，结构成功不代表语义正确。')


if __name__ == '__main__':
    asyncio.run(main())
