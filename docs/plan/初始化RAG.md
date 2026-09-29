# 初始化 RAG 知识库

## 目标与当前进度

完成 RAG 基础初始化：Embedding 与 Milvus 客户端、知识表模型、Markdown 基础切块、原文入库、前后块关联、向量化与命令行检索冒烟。

当前已完成上述基础链路。最近一次真实验证中，51 个知识块已向量化，pending 为 0，PostgreSQL done 与 Milvus 主键对应；命令行检索冒烟能召回相关知识。这里记录的是已完成的验证结果，不代表数据库的实时状态。

本文保留初始化阶段的实现记录。长表格拆分、关键条款标记、逐块查重、前端知识库管理、历史对话挖知识与聊天接入，移至 [知识库录入与管理](知识库录入与管理.md)，后续推进顺序以新计划为准。

## 本项目的约定

- PostgreSQL 保存知识原文和处理状态；Milvus Standalone 保存可重建的向量检索副本，继续使用现有 Docker 部署。
- Embedding 使用硅基流动 `Qwen/Qwen3-Embedding-0.6B`，固定 1024 维，复用 `CHAT_API_KEY`，通过 OpenAI 兼容接口调用。
- Python 使用 Conda 的 `douzi` 环境，依赖先声明在 `backend/requirements.txt`，再安装；数据库和模型配置以本项目现有环境为准。
- 表结构由 Alembic 管理，复用已有 `knowledge_chunks`、`qa_extraction_staging`；不新增文档表或 `document_id`。已应用的迁移不直接改写，确需改表时新增迁移。
- 只做 dense 向量检索，不做关键词召回、混合检索、重排、LangGraph、Langfuse 或定时调度。
- 去重采用确定性的文本规则，不使用旧设计中的语义去重。知识录入以“问法＋正文”指纹查重，避免同标题下不同内容被误删。
- 后台使用现有 React 前端和 FastAPI API，只面向本地单人开发；本轮不做登录、审计、多人协作、知识单条编辑删除或版本管理。

整体流程：

```text
Markdown → 切块 ────────────────────────┐
历史对话 → 抽取问答 → 暂存 → 去重 ───────┤
                                       ↓
                         PostgreSQL 原文（pending）
                                       ↓
                         Embedding → Milvus upsert
                                       ↓
                         PostgreSQL 标记 done

用户问题 → Agent 调用 query_faq → 问题向量化 → Milvus Top-K → 根据知识回答
```

## 步骤一：验证 Embedding，封装基础客户端

**进度**：Embedding 冒烟已由用户验证；Embedding 封装和 Milvus 客户端均已完成。Milvus 的 10 项测试通过，包含独立集合的真实写入、搜索、重复覆盖及不兼容结构保护。当前提供同步 SDK 基础操作；异步业务接入时在线程内完成连接、操作与关闭，不在事件循环中直接调用。

**要做什么**

- 运行已有 `backend/scripts/smoke_embedding.py`，验证真实服务可用、响应非空、向量长度为 1024。
- 在 `backend/app/core/embeddings.py` 封装批量文本向量化和单条问题向量化，供建库与检索共用。
- 在 `backend/app/knowledge_base/milvus_client.py` 封装连接、集合初始化、按主键 upsert 和搜索。
- 补充 Top-K 与最低相似度配置。索引类型在实现时核对 Milvus 3.0 Standalone 官方接口，距离度量采用 COSINE；阈值通过后续样例验证，不照搬 BGE-M3 的数值。

**要点**

- `knowledge` 集合使用 PostgreSQL chunk ID 作为 INT64 主键，不自动生成 ID；向量固定 1024 维。
- Milvus 同时保存问法、答案和必要的来源元数据，在线直接返回知识，不再查询 PostgreSQL 原文。
- 检查嵌入响应条数、顺序和维度；上游失败要明确报错。已有集合结构不匹配时提示原因，不自动删库重建。
- 实际编码前核对所用版本 API。真实冒烟与默认测试分开，默认测试使用替身，不调用付费接口。

**完成标准**：真实 Embedding 冒烟通过；使用独立测试集合完成写入和检索，确认客户端可用。

## 步骤二：补齐知识表模型与读写方法

**进度**：两张表的 ORM 映射已完成。`knowledge_repository.py` 已提供原文插入、前后块连接、分批读取 pending 和逐块回填 done 的方法；已用独立 schema 验证 PostgreSQL 写入。暂存表方法随对应业务步骤实现。

**要做什么**

- 在 `backend/app/db/models.py` 增加 `KnowledgeChunk`、`QaExtractionStaging`，与 `0002` 迁移保持一致。
- 在 `backend/app/db/knowledge_repository.py` 按业务步骤逐步增加读写方法：文档入库先需要插入知识块、连接前后块；向量化时再增加读取 pending、标记 done；暂存状态流转与统计留到相应业务实现时增加。
- 明确字段映射：PostgreSQL 的 `questions` 对应检索结果中的 `question`；`vector_id` 保存对应 chunk ID 的字符串形式。

**要点**

- 正式知识状态只有 `pending / done`；暂存状态为 `extracted / kept / discarded`。
- 只有 `category + questions + answer` 参与向量化；章节路径、内容类型、关键条款标记和前后块指针仅作为元数据。
- 按对应业务步骤测试读写、去重、状态流转与失败恢复；更新现有仅断言三张业务表的模型测试。

**完成标准**：两张知识表的 ORM 映射和读写方法随实际业务逐步验证；重复录入和状态更新在相应步骤实现后测试。

## 步骤三：实现 Markdown 切块与原文入库

**进度**：六份 Markdown 知识材料已放入 `backend/data/kb/`。`chunking.split_sections()` 按一至四级标题划分章节；`documents.build_chunks()` 将有正文的章节映射为知识块，保留标题路径；超过 400 字的普通章节按自然边界继续拆分，相邻块保留约 60 字的完整句子重叠。后续管理阶段已补充表格按行拆分，每块最多 20 行数据并重复表头；预览使用新规则，已有入库数据未自动改写。`sources.py` 统一记录六份材料的内容类型，`scripts/preview_kb.py` 可按文件预览知识块，不写数据库。`scripts/build_kb.py` 在没有已有文档块时逐块写入 PostgreSQL，每块独立提交，并按文件内顺序连接前后块；已有文档块时跳过整次导入。已入库的 51 块经逐条比对源文件后回填链接，并验证六份文件之间互不相连。若中途失败留下部分数据，当前版本需要清理后重跑。`is_key_clause` 已在后续管理阶段支持标题末尾的 `[关键条款]` 显式标记，原先入库数据未自动更新。后续管理阶段已统一材料中的运费、退款时限及会员折扣口径，正式用于客服回答前需重建已有知识数据以同步源文件。

**要做什么**

- 使用 `backend/data/kb/` 中的六份知识材料，包含退货政策、售后手册、商品 FAQ、开票配送、会员权益和商品规格；先选择有代表性的文件验证运费说明、大表格、长段落和关键条款切块。
- 用 `backend/app/knowledge_base/chunking.py` 实现切分规则，`documents.py` 负责字段映射，`sources.py` 统一维护材料清单。
- 使用 `backend/scripts/preview_kb.py` 只读预览切块；后续新增 `backend/scripts/build_kb.py`，复用同一套切块逻辑，把选中的材料写入 PostgreSQL 为 pending。

`documents.py` 将每个有正文的章节映射为知识块：`questions` 取当前章节标题（FAQ 的标题即真实问法），`answer` 取章节正文，`section_path` 保存从顶层到当前标题的完整路径，`category` 取上级标题路径；只有顶层标题时，以该标题作为分类。`content_type` 由调用方根据 `sources.py` 的文件映射传入：商品 FAQ 为 `faq`、退货及开票配送和会员规则为 `policy`、售后手册为 `manual`、商品规格为 `spec`。`is_key_clause` 用于标记关键条款，判定规则在实现该功能时确定。

**要点**

- 按 Markdown 标题层级切分并保留章节路径；普通章节尽量完整，超长内容递归切分，重叠尽量落在句末边界。
- 短章节保持正文完整；长章节按自然边界拆分并在相邻块间保留完整句子。长表格按完整数据行分组，每块重复表头；关键条款采用明确标记并尽量保持完整。
- 政策和手册用当前标题作为问法、上级标题路径作为分类；FAQ 保留真实问法。
- 同一文档入库取得 ID 后连接前后块，重复导入时不跨文档错误连接。预览、CLI 和后续页面必须共用同一套切块逻辑。

**完成标准**：预览不写数据库；表格表头、章节路径和正文完整性正确；同一材料重复导入不产生重复知识块。

## 步骤四：实现向量化与中断恢复

**进度**：`knowledge_base/vectorization.py` 已实现每次读取最多 100 块 pending、批量 Embedding 与 Milvus upsert、逐块回填 done 的循环；`scripts/vectorize_kb.py` 作为命令行入口输出处理数和剩余 pending。失败时停止，已完成块不回滚；使用 PostgreSQL 主键重复 upsert 可覆盖之前写入的向量。已用模拟失败测试验证续跑，并完成真实 Milvus 入库验证：51 块 done、0 块 pending，两边主键一致；`scripts/smoke_retrieval.py` 已验证问题向量化到知识召回的真实链路。

**要做什么**

- 在 `backend/app/knowledge_base/vectorization.py` 实现读取 pending → 批量向量化 → Milvus upsert → 回填 vector_id 并标记 done。
- 新增 `backend/scripts/vectorize_kb.py`，输出处理数量、失败信息和剩余 pending 数量。

**要点**

- 先提交 PostgreSQL 原文，再调用 Embedding 和 Milvus；向量写入成功后才能标记 done。
- 任一步失败都保留可重试状态，不删除已保存原文。Milvus 写入成功但 PostgreSQL 回填失败时，重跑使用相同主键覆盖，不产生重复向量。
- 重跑只处理 pending；分批执行，避免一次把全部知识放进内存。页面与 CLI 复用同一个向量化入口。
- 验证一致性时核对主键集合，不能仅凭两边条数相同就断言一致。

**完成标准**：注入中途失败后，重跑能补齐剩余记录；全部完成时 pending 归零，done 记录与 Milvus 主键对应，无重无漏。

## 初始化阶段收尾与后续入口

- [x] 真实 Embedding 返回 1024 维，基础客户端可用。
- [x] 六份材料完成基础切块、PostgreSQL 入库和文件内前后块关联。
- [x] 分批向量化、逐块回填与失败续跑已验证。
- [x] 真实入库后核对 PostgreSQL 与 Milvus 主键，命令行检索冒烟通过。

初始化完成不代表建库全流程完成。表格按行拆分已在后续管理阶段实现，关键条款显式标记已补充但未回填已有数据，原文导入仍使用整次跳过的简单保护；这些限制在下一阶段完善。

下一阶段见 [知识库录入与管理](知识库录入与管理.md)：先做材料清单与切块预览页面，再完善切块和逐块查重，增加手工录入、向量化管理、检索自测、历史对话挖知识，最后接入客服聊天。页面、API 和脚本复用现有基础逻辑。
