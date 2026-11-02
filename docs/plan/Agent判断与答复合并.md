# Agent 判断与答复合并设计与实施计划

> 状态：已完成。相关回归192项、最终后端全量578项、前端45项与真实模型3条验收通过；独立评审通过。
> 执行：后续在当前会话按任务实施，沿用 Superpowers executing-plans；不自动提交或推送。
> 后续更新：运行层已接入[内存检查点](内存检查点与跨轮状态续接.md)，当前stream_graph接收service准备好的graph和config；本文件其余内容保留当时合并记录。

**Goal：** 一个模型节点同时判断工具调用和生成答复，减少一次模型请求及相应的专用状态、提示词和路由。

**Architecture：** 保留 `agent_llm ↔ agent_tools` 循环；模型有工具申请就继续查询，无工具申请就直接给出答案或追问并结束。运行层发布模型的普通文字，工具结构化数据继续留在内部。

**Tech Stack：** 沿用 LangGraph、LangChain ChatOpenAI、FastAPI SSE、PostgreSQL 和现有只读工具。

## 一、已确定的取舍

- 用户决定合并，并明确允许展示“我来查询一下”这样的过程说明。
- 用户要求：“一个功能的实现，一定是优先考虑简单，开发投入比的。不要上来就想太多复杂的东西。”
- 采用单模型节点直接判断和回答。继续保留两个阶段会多一次模型调用；把两个阶段塞进同一个函数也没有减少调用，均不采用。
- 保留现有预算、错误处理、引用和消息保存；本次不同时改造日志节点、消息存储或 checkpointer，不增加新封装层。

## 二、目标流程

```text
既有分流 / 知识证据闸
    ↓
agent_llm：一次模型调用
    ├ 有工具申请 → agent_tools → 回到 agent_llm
    ├ 直接回答或追问 → END
    └ 达到限制 → stop_reply → END
```

不计意图识别调用：直接追问只需1次Agent模型调用；一次工具查询后回答需2次；两次依赖查询后回答需3次。

## 三、代码变更

| 文件 | 计划修改 |
| --- | --- |
| `backend/app/graph/nodes/agent_llm.py` | 统一系统要求，删除READY及决策/答复两阶段指令。使用`model.bind_tools(tools).astream(...)`，合并片段为完整AIMessage；有工具申请就保留申请，无工具申请就填写answer。保留最新一份累计usage及现有有效性检查。 |
| `backend/app/graph/nodes/agent_reply.py` | 删除；流式收集和完整性检查并入现有模型节点。 |
| `backend/app/graph/state.py` | 删除agent_ready字段及初始化。 |
| `backend/app/graph/routing.py` | route_after_agent返回`agent_tools / stop_reply / end`；停止原因优先，其次看最后AIMessage是否包含tool_calls。删除route_after_reply。 |
| `backend/app/graph/build.py` | 删除agent_reply导入、注册和连线；模型正常答复直接接END，保留现有逐行排版和简短节点注释。 |
| `backend/app/graph/runtime.py` | 文字来源由agent_reply改为agent_llm；只转发其AI消息的普通文字。工具申请/结果的内部事件、进度及固定回复继续沿用。按每次模型调用核对文字片段，不再把多轮过程文字与最后一条答案直接比较。 |
| `backend/app/graph/nodes/forced_rag.py` | 将首次知识引用编号从模型上下文准备移到此处，复用number_knowledge_hits，返回citations；保证首次模型输出文字前已有引用列表。 |
| `backend/app/services/chat.py` | 汇集本轮公开delta；收到成功的内部answer事件时，保存整段可见文字，再发送done。工具审计保存方式沿用现状。 |

模型节点仍是普通函数：`async def agent_llm(state: ConversationState, *, model: BaseChatModel) -> dict`。现有上下文、预算、用量函数保留在同一文件；删除仅用于两阶段的`final`、`reserve`参数，不新建模型适配器或事件类。

### 输出与保存

- 模型文字：“我来查询一下。”及随后答案可以显示；当前前端将它们追加到同一条助手回复。
- `tool_calls`、参数片段、ToolMessage原文、推理和用量字段不直接转为delta。判断依据是来源节点、消息类型和普通文字字段，不使用字符串黑名单。
- 提示词要求不要在正文展示内部工具名、原始参数JSON和调试内容；不把此提示词当作敏感信息保护保证。
- State的answer表示最后一条完整答复；聊天数据库保存本轮所有公开delta拼接的文字，保持刷新后的记录与页面一致。
- runtime只在图成功结束后发出内部answer；service保存成功才继续发送done。生成失败、截断和断连仍不保存为成功答复。

### 预算和结束

- 保留6次模型调用、累计12000 token、单次最多1024输出，不再预留独立答复调用。
- 第6次直接回答可以正常完成；第6次仍申请工具则停止，不执行这批工具，由stop_reply闭合申请并固定收尾。
- 每次调用前检查剩余额度；返回工具申请后再检查实际累计用量。保留最新非空usage，避免供应商分片累计值被反复相加；缺失usage仍标记估算。
- 正常文字答复要求finish_reason=stop。有有效工具申请时允许tool_calls或stop；缺失正常结束标记、内容过滤和无效输出继续失败处理。length保留output_limit语义，流式入口报错，独立图可固定收尾。

## 四、实施任务：合并模型节点并接通现有聊天

**修改范围：** 上表8个文件，以及对应既有测试；不创建新业务模块。

**接口：** build_graph(model)、stream_graph(state, model=model)、stream_chat(...)及公开SSE协议保持不变；state移除agent_ready，route_after_agent以end表示正常结束。

- [x] **1. 先调整测试，观察旧实现不符合新要求。** 修改test_graph_agent.py、test_graph_build.py、test_graph_state.py及test_graph_agent_tools.py中的路由断言；将test_graph_reply.py仍有价值的校验并入模型节点测试后删除该文件。直接答复写入answer、一步工具后只需两次模型调用、末次调用边界和State无agent_ready都应在旧实现下失败。
- [x] **2. 按目标流程修改节点与图。** 删除专用答复节点、READY、独立答复预算和相关路由；保留只读工具、知识证据闸、引用快照及现有累计usage修正。test_graph_knowledge.py增加预检索引用已编号的断言，更新旧返回值预期。
- [x] **3. 调整流式与保存测试，再改runtime和service。** 在test_graph_runtime.py、test_chat.py中验证下列检查重点，确保旧的“仅最终答复节点流式输出”断言已替换；保留受控真实SDK传输测试，不只模拟模型对象。
- [x] **4. 运行相关回归，再执行后端非live全量与前端既有测试。** 按下面命令记录实际结果；没有运行的检查不写为通过。
- [x] **5. 真实模型少量验收及文档同步。** 验证知识引用、物流查询、订单→商品依赖查询三个样例；记录实际工具、调用次数与保存结果。更新现有设计和验证报告，旧记录保留为历史。未获指示不提交或推送。

## 五、检查重点

| 场景 | 必须验证的行为 |
| --- | --- |
| 模型先说过程文字再申请工具 | 受控传输中首段可在模型完成前读取；两轮文字顺序正确，正文与工具申请处于同一片段时也不丢普通文字。 |
| 工具申请、结果和其他节点输出 | 工具参数、调用ID、原始结果中的测试标记，以及分类JSON均不自动进入SSE文字；内部工具记录仍保存。 |
| 知识类直接回答或继续FAQ查询 | citations先于相关文字，预检索和后续FAQ保持统一编号及首次快照。 |
| 多轮文字、超限固定收尾 | service保存的完整助手正文等于本轮公开delta的拼接；成功后才done，不能因只比较最后答案而误报错。 |
| 截断、EOF、内容过滤、取消及保存失败 | 保留现有失败测试；没有成功答案或保存失败时不发done，关闭生成器会清理底层模型流。 |

## 六、验证命令

先运行覆盖本次变更的既有测试：

```bash
/opt/miniconda3/envs/douzi/bin/python -m pytest backend/tests/test_graph_*.py backend/tests/test_chat.py backend/tests/test_citations.py -q --tb=short -p no:cacheprovider
```

再运行后端非live全量，在frontend目录运行前端测试：

```bash
/opt/miniconda3/envs/douzi/bin/python -m pytest -m 'not live' -q --tb=short -p no:cacheprovider
node --test tests/*.test.mjs
```

## 七、设计与过程记录

- 2026-11-01：用户原话“我打算合并，你可以计划一下”，并补充优先考虑简单与开发投入比。
- 已确认允许展示简短查询过程文字；按此删除额外答复调用，保留现有必要行为，不扩展其他能力。
- 已核对当前节点、运行层、服务、测试及本地参考实现；实施前按要求用Context7核对带工具astream和消息片段接口。当前仅计划，未安装依赖、改业务代码或执行新方案测试。
- 自查：合并带来的引用时序、整段保存和累计usage问题均有明确归属及测试；未新增节点或通用层。其余实现细节使用现有函数直接完成。


### 2026-11-01：合并实现与回归

- 用户原话：“你开始按计划实现代码吧”“记住代码简洁性，以及适当的代码注释”。
- 产出：移除独立答复节点及就绪状态，保留普通函数和现有辅助函数；引用前置到强制检索，运行层按次核对文字，服务保存整段可见回复。
- 纠偏：不新增抽象层，不同时改造持久化或日志；六次调用均可判断与回答。
- 验证：测试迁移后先观察26失败、38通过；实现后相关回归192通过，前端45通过。
- 翻车与返工：流式消息对残缺JSON容错解析，旧非法参数用例暴露问题；核对已安装解析器后，增加流结束时的严格JSON检查并通过原失败用例。测试迁移中清理漏删的旧阶段占位响应，并修正测试工具替换位置。
- 文档核对：Context7连接传输失败，改查[官方模型接口](https://docs.langchain.com/oss/python/langchain/models)与[图流式接口](https://docs.langchain.com/oss/python/langgraph/streaming)，以及当前安装版本的消息解析实现。


### 2026-11-01：全量验证与真实验收

- 关键产出：[验证报告与演示命令](../evaluation/Agent判断与答复合并验证.md)。后端全量578 passed、13 deselected，前端45 passed；保留1条既有依赖弃用警告。
- 真实模型3条通过：知识1次、物流2次、订单→商品3次Agent调用，含引用、工具依赖及整段保存核对；测试写入隔离schema，完成后清理。
- 翻车与返工：全量首跑与真实验收发现本地数据库连接拒绝，确认已有容器全部停止；启动原有服务后验证通过，未重建数据卷。
- 纠偏：沿用当前分支与未提交修改，不自动提交或推送。代码保持普通函数，未引入新依赖或抽象层。


### 2026-11-01：最终评审与自查

- 独立只读评审通过，无严重、重要或轻微问题；评审另外复跑58项相关测试通过。
- 自查返工：调用前预算不足的返回值漏记route；增加整图断言，确认None与business不一致后补回原字段。未新增分支或辅助函数。
- 边界保持：不增加checkpointer或日志架构，不改引用元数据存储；当前供应商与3条样例结果不推广为普遍兼容性、性能保证。


### 2026-11-01：finish

- 最终修正后，预算提前停止回归1项通过；后端非live全量再次578 passed、13 deselected、1条既有依赖弃用警告。前端45项与真实模型3条结果见验证报告。
- 交付：本文件为设计与开发过程记录，[验证报告](../evaluation/Agent判断与答复合并验证.md)包含测试结果和演示命令。
- 沿用当前分支保留修改，未提交、推送或合并；未改动无关功能。已启动现有本地依赖容器供验证和后续开发使用。

### 2026-11-01：提示词与节点就近维护

- 用户原话：“agent_llm.py需要的提示词，干脆直接搓到这个py里吧？”
- 产出：完整AGENT_SYSTEM_PROMPT放在agent_llm.py顶部；删除core/prompts.py中的旧客服提示词和模板，验证脚本及测试改为引用节点中的同一份常量。
- 校验：正式Agent迁移前后的提示词逐字一致；后端非live全量578 passed、13 deselected、1条既有依赖弃用警告，验证脚本编译通过。没有修改节点执行逻辑或新增抽象。
- 纠偏与返工：无。售后提取和知识抽取提示词保留原位置；本次未重新调用真实模型。
