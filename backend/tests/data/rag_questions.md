# RAG 评测集

`rag_questions.jsonl` 共 300 题，供纯向量、BM25、混合、混合加精排四组共用。

| category | 类型 | 数量 |
|---|---|---|
| policy | 通用政策 | 60 |
| product_model | 具体型号 | 60 |
| colloquial | 口语问法 | 60 |
| multi_source | 跨章节组合问题 | 60 |
| unanswerable | 知识不足，应拒答 | 60 |

每行一道题：

```json
{
  "case_id": "product_model-001",
  "category": "product_model",
  "question": "MH-LP100 的废砂盒多久倒一次",
  "reference_sections": [["商品规格手册 / 智能猫砂盆 Pro(型号 MH-LP100)"]],
  "answer_points": ["5 至 7 天", "7 天(单猫)"],
  "should_refuse": false
}
```

- `case_id`：稳定题号
- `reference_sections`：预期证据组。组内的完整路径互为可接受替代项，命中任意一个即可；组与组之间需要全部满足。跨章节题有多组。后续指标按完整路径精确匹配，不做章节子串匹配。
- `answer_points`：标准答案要点，供证据覆盖度及答案覆盖度评测。机械字符串命中仅作为辅助指标，不等同于语义正确。
- `should_refuse`：是否因知识不足而应拒答；库外题的证据组和答案要点均为空。明确有否定政策依据的问题属于可答题，不能因为答案是“不支持”就算库外。

## 相对修正

- `policy-022`：统一为银卡会员，按当前原文标注“累计消费 1000 元起”“9.5 折”。
- `policy-028`：原题问积分兑换小样是否包邮，标了当前原文没有的“6 元运费”；改为问兑换需要多少积分，标注“800 积分”“猫零食小样”。
- `multi_source-009`：银卡折扣从“95 折”修正为“9.5 折”。
- `unanswerable-003`：原发票邮寄地址问题已有部分依据，改为原文未说明的“发票开错抬头后重开审核要多久”。
- `unanswerable-030`：原“能寄到日本吗”可用“不支持海外配送”作答，改为不存在的 `MH-LP999` 型号容量，检验相近型号误召回。

## 校验

仓库根目录运行：

```sh
PYTHONPATH=backend /opt/miniconda3/envs/douzi/bin/python -m scripts.validate_rag_questions
PYTHONPATH=backend /opt/miniconda3/envs/douzi/bin/python -m scripts.validate_rag_questions --check-knowledge
```

第一条校验题号、问题去重及标注结构；第二条只读 PostgreSQL，额外核对已完成向量化知识的完整章节路径及答案要点。不调用模型，不修改知识库。当前 300 题结构与可答题证据标注核对通过。

该校验不能证明每道题的预期证据组完整，也不能自动证明库外题没有答案；后续发现歧义应修正标注并记录。部分题目与先前门槛校准样例相同或接近，因此这份题库可用于四策略固定对比，不能宣称是完全未见过的独立测试集。后续如根据题目调参，应另留独立验收题，避免反复调参后只报告同一批题的成绩。
