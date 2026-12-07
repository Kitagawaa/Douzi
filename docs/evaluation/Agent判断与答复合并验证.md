# Agent 判断与答复合并验证

日期：2026-11-01。设计与开发过程见[合并计划](../plan/Agent判断与答复合并.md)。

## 实现结果

模型判断和答复合并为 agent_llm；有工具申请进入 agent_tools，没有申请直接结束。删除 agent_reply、agent_ready 和独立答复预算，不新增业务模块或抽象层。

普通正文可包含简短查询说明，工具参数、结果和推理字段不自动转为正文。引用先于相关文字发布；聊天服务成功结束后保存本轮全部可见文字，保存成功才发送 done。最多6次 Agent 调用、12000累计 token、单次1024输出，意图识别不计入 Agent 次数。

## 自动化验证

在项目根目录运行：

```bash
/opt/miniconda3/envs/douzi/bin/python -m pytest backend/tests/test_graph_*.py backend/tests/test_chat.py backend/tests/test_citations.py -q --tb=short -p no:cacheprovider
/opt/miniconda3/envs/douzi/bin/python -m pytest -m 'not live' -q --tb=short -p no:cacheprovider
```

在 frontend 目录运行：

```bash
node --test tests/*.test.mjs
```

- 相关回归：192 passed。
- 后端全量：578 passed，13 deselected；1条既有 Starlette/AnyIO 弃用警告。
- 前端：45 passed。
- 验证包含：受控真实SDK传输首段提前可读、同一片段正文与工具申请并存、多轮文字和引用顺序、整段保存、最后一次调用、累计usage不重复计算、残缺工具JSON、EOF/内容过滤/截断、取消关闭和保存失败无done。
- 全量首跑因已有数据库容器停止而失败；启动原有 PostgreSQL 和检索服务后重跑通过。未重建数据卷或调整业务代码规避失败。

## 真实模型验收

使用实际模型与知识检索；会话写入临时 PostgreSQL schema，读取工具继续使用已有模拟业务数据。逐次记录模型HTTP请求并核对数据库，完成后删除临时schema。

| 输入 | Agent 调用次数 | 工具顺序 | 首段 / 总耗时 | 保存与展示 |
| --- | --- | --- | --- | --- |
| 运费怎么算？ | 1 | 强制检索后直接回答 | 10.90s / 19.24s | 一致，有引用 |
| 订单1001的物流到哪了？ | 2 | query_logistics | 1.69s / 4.96s | 一致 |
| 先查订单1001买的是什么，再查这个商品目前的价格和库存。 | 3 | query_order → query_product | 12.57s / 16.31s | 一致 |

第三例同时核对商品工具入参确实来自订单结果。次数均不含意图识别。耗时仅代表这次3条样例，不作为性能保证。

详细本地记录：backend/data/evals/graph/2026-11-01-agent-merged.json（评测数据目录按既有规则忽略提交）。

## 演示

按项目 README 启动后端和前端，在聊天页输入上表问题即可。也可在后端已启动时读取SSE：

```bash
curl -N http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"agent-demo","message":"先查订单1001买的是什么，再查这个商品目前的价格和库存。"}'
```

正文通过 delta 逐段显示，工具进度为 tool，成功结束为 done。模型是否输出简短查询说明由实际生成决定。

## 评审

独立只读评审通过，无需修复的严重、重要或轻微问题；评审另外复跑58项相关测试通过。

最终自查补回了调用前超限时的route记录：先观察整图测试失败，再修正返回值；最终后端全量再次578项通过。持久化架构、引用元数据单独落库及其他供应商兼容性保持原边界，不在本次扩展。
