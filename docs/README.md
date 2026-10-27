# 项目文档

- `plan/`：功能设计、实现计划与开发过程。
- `evaluation/`：测试和评测说明、结果报告、门槛比较与验证数据。

## 测试与评测

- [回答疑点重跑结果](evaluation/回答疑点重跑结果.md)：9 个疑点的重新生成、判分和首轮对比。
- [回答质量评测结果](evaluation/回答质量评测结果.md)：完整 300 题的生成评分与人工复核记录。
- [回答质量评测方案](evaluation/回答质量评测方案.md)：生成、覆盖度、忠实度及拒答评测计划。
- [知识检索评估](evaluation/知识检索评估.md)：指标口径、脚本与运行方式。
- [四策略检索评测结果](evaluation/四策略检索评测结果.md)：300 题结果及门槛调整。
- [早期精排校准数据](evaluation/rerank-evaluation.json)：24 题小样本。
- [精排门槛对比](evaluation/rerank-threshold-comparison.json)：0.5 与 0.3 的比较。
- [聊天抽查记录](evaluation/rerank-chat-smoke.json)：实际生成回答的少量抽查。

运行时生成的完整评测原始数据仍在 `backend/data/evals/`，由评测说明链接；题库放在 `backend/tests/data/`。
