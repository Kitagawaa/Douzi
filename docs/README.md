# 项目文档

- `plan/`：功能设计、实现计划与开发过程。
- `evaluation/`：测试和评测说明、结果报告、门槛比较与验证数据。

## 功能设计

- [低置信度问题自动入池](plan/低置信度问题自动入池.md)：检索诊断、工具内部数据传递、聊天写入及验证计划。

- [低置信度问题池表设计](plan/低置信度问题池表设计.md)：字段、证据快照约定与建表迁移。

- [答案引用与来源追溯](plan/答案引用与来源追溯.md)：证据编号、SSE 来源事件、前端引用详情及代码实施计划。

- [Query 改写与检索接入](plan/Query理解与检索改写.md)：标准问法、同义词扩展及检索接入计划。

## 测试与评测

- [低置信度入池验证](evaluation/低置信度入池验证.md)：聊天接入、写入失败隔离与数据库事务验证。

- [多轮 FAQ 参数验证](evaluation/多轮FAQ参数验证.md)：带历史与仅当前消息的工具选择、keyword 补全对照。

- [回答满意度反馈验证](evaluation/回答满意度反馈验证.md)：点赞/点踩、一次性锁定和纯前端状态验证。

- [答案引用验证](evaluation/答案引用验证.md)：来源编号、聊天事件与真实模型小样例验证。

- [Query 改写全量检索评测](evaluation/Query改写全量检索评测.md)：300 题配对结果、分类指标和改善/退化样例。

- [Query 改写小批量对比](evaluation/Query改写小批量对比.md)：8 题配对结果、超时回退及门槛表现。

- [Query 改写耗时诊断](evaluation/Query改写耗时诊断.md)：连接、响应等待及解析耗时定位。

- [Query 改写冒烟验证](evaluation/Query改写冒烟验证.md)：独立脚本、实际改写结果与扩展词边界问题。

- [回答疑点重跑结果](evaluation/回答疑点重跑结果.md)：9 个疑点的重新生成、判分和首轮对比。
- [回答质量评测结果](evaluation/回答质量评测结果.md)：完整 300 题的生成评分与人工复核记录。
- [回答质量评测方案](evaluation/回答质量评测方案.md)：生成、覆盖度、忠实度及拒答评测计划。
- [知识检索评估](evaluation/知识检索评估.md)：指标口径、脚本与运行方式。
- [四策略检索评测结果](evaluation/四策略检索评测结果.md)：300 题结果及门槛调整。
- [早期精排校准数据](evaluation/rerank-evaluation.json)：24 题小样本。
- [精排门槛对比](evaluation/rerank-threshold-comparison.json)：0.5 与 0.3 的比较。
- [聊天抽查记录](evaluation/rerank-chat-smoke.json)：实际生成回答的少量抽查。

运行时生成的完整评测原始数据仍在 `backend/data/evals/`，由评测说明链接；题库放在 `backend/tests/data/`。
