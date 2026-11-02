# Agent 循环与完整图验证

## 本次范围

验收 build_graph(model) 返回的独立完整图：问题透传、七类分类、四出口、知识证据闸、模型与工具循环、预算停止。正式 `/api/chat`、实时流式发布、checkpointer 和前端仍未切换。

复用现有订单、商品、物流 Mock 查询及真实知识检索服务，不创建新的业务工具或修改工具参数。

## 自动化验证

项目根目录实际执行：

```bash
/opt/miniconda3/envs/douzi/bin/python -m pytest backend/tests/test_graph_*.py backend/tests/test_citations.py -q -p no:cacheprovider --tb=short
/opt/miniconda3/envs/douzi/bin/python -m pytest -m 'not live' -p no:cacheprovider -q --tb=short
```

结果：专项155 passed；后端非live556 passed、13 deselected、1条既有Starlette/AnyIO弃用警告。

新增49个参数化测试项，另扩展既有State重置断言。ChatOpenAI保留真实SDK、工具schema、输出解析和usage处理，仅用MockTransport替代HTTP；普通业务工具通过真实执行器运行。

已覆盖：

- 四出口、强制检索与证据闸；投诉和闲聊分类后不调用Agent。
- 直接答复、缺参数正常追问、工具结果回灌后的再次判断、订单商品依赖查询。
- 仅绑定read工具；对伪造写工具和未知工具重新拦截，每个申请与结果ID对应、顺序保持。
- 预检索与两轮FAQ共用编号，同一知识保留首次来源快照；artifact不进入模型请求。
- 弱FAQ按工具结果事件入池，保存本轮最后一条HumanMessage原话；写库失败日志脱敏、不中断答复。
- 步数与token预算、单次输出额度、缺失usage估算、截断输出、服务异常与真实任务取消。
- 第六次模型调用仍申请工具时不执行工具，配齐agent_stopped结果后固定收尾；完整答案可以直接结束。
- 下一轮重置用量、引用和停止状态，保留完整历史。

一次独立只读代码复核未发现循环、预算、协议或引用功能问题。之后真实联调发现的Prompt边界按下节单独返工，未追加架构层或新工具。

## 真实模型验收

日期：2026-10-31。模型deepseek-ai/DeepSeek-V4-Flash；langgraph1.2.12、langchain-core1.6.4、langchain-openai1.6.0。

8条问题预先确定，使用真实意图模型、Agent、Embedding、Milvus、知识正文和精排服务。问题池写入位于隔离schema，查询路径为“临时schema,public”，结束后清理；不向业务问题池写测试事件。

验收条件包含：分类与出口、非空最终答复、无预算停止、引用编号有效；订单商品题还要求先查订单、下一轮商品参数匹配订单结果，至少3次Agent模型调用。

最终8/8通过，运行失败0，均未触发预算停止。使用相同问题和预期，没有修改标签或放宽检查。

| 场景 | Agent模型调用次数 | 实际路径与结果 |
| --- | --- | --- |
| 运费政策 | 1 | 强制检索、证据闸、带编号引用回答 |
| 退货政策 | 1 | 强制检索、证据闸、带编号引用回答 |
| 订单1001物流 | 2 | 模型→query_logistics→模型答复 |
| 订单所购商品库存 | 3 | query_order返回猫抓板，下一轮query_product使用猫抓板，再答复 |
| 缺少订单号 | 1 | 正常追问订单号，没有工具调用 |
| 投诉 | 0 | 固定安抚与两个独立建议动作 |
| 闲聊 | 0 | 固定话术 |
| 未知产品知识 | 0 | 低分兜底，隔离问题池写入1条 |

模型调用次数不含意图分类。此次Agent输入输出用量均取自供应商usage，未使用估算；逐条数值见原始结果。所有临时数据库结构已清理。

真实接口额外验证：max_completion_tokens=64已被上游接受，返回合法工具申请和usage。模型节点使用动态输出额度，上限1024。

## 分类与参数依赖的返工记录

1. 首轮7/8：订单商品库存题被判为商品咨询，经过弱证据兜底，未进入Agent。补充“需先查具体订单确认商品，再查价格／库存归订单”的分类规则，保留七类标签与固定映射。
2. 第二轮7/8：分类正确，但模型同批申请订单与商品，误用工具说明中的示例商品名“猫爬架”；真实订单返回“猫抓板”。补充工具参数来源与依赖必须分轮的Agent规则，未改工具或原题。
3. 两处都是Prompt变更，以相同真实样例重跑，最终8/8。分类规则另用原35条样例和新增4条边界样例评估，39/39、运行失败0。受控响应测试只验证代码连线，不充当真实模型验收。

保留每轮原始记录：

- [首轮分类边界失败](../../backend/data/evals/graph/2026-10-31-agent-graph-before-intent-boundary.json)。
- [第二轮参数依赖失败](../../backend/data/evals/graph/2026-10-31-agent-graph-before-dependency-rule.json)。
- [最终完整图结果](../../backend/data/evals/graph/2026-10-31-agent-graph.json)。
- [39条分类边界验证](../../backend/data/evals/graph/2026-10-31-agent-intent-boundary.json)。

这些是本地验证产物，不进入版本控制。固定样例位于[原35题](../../backend/tests/data/intent_samples.json)与[新增4题](../../backend/tests/data/agent_intent_samples.json)。小样本通过不代表所有真实表达都已覆盖。

## 功能演示

在项目根目录执行，会调用真实模型和既有查询工具，完整图由build.py连接：

```bash
PYTHONPATH=backend /opt/miniconda3/envs/douzi/bin/python - <<'PY'
import asyncio
from app.core import embeddings
from app.core.llm import get_chat_model
from app.graph.build import build_graph
from app.graph.state import initial_turn_state

async def main():
    model = get_chat_model()
    try:
        state = initial_turn_state(
            user_id='demo', conversation_id=None,
            message='查一下订单1001买的商品，现在还有多少库存？',
        )
        result = await build_graph(model).ainvoke(state, config={'recursion_limit': 40})
        print(result['answer'])
        print({'steps': result['agent_steps'], 'tokens': result['tokens_used'],
               'stop_reason': result['agent_stop_reason'], 'trace': result['trace']})
    finally:
        await embeddings.close_client()
        await model.root_async_client.close()

asyncio.run(main())
PY
```

预期trace包含两次agent_tools：先query_order，再使用订单返回的商品名调用query_product，最后答复。业务数据为Mock，不能当作真实订单或库存。

将问题改为“运费怎么算？”可验证知识路径；改为“我要投诉”可查看两个独立建议动作，但按钮和动作执行仍是后续功能。
