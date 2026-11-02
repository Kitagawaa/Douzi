# Agent 循环与完整图设计

> 状态：本阶段独立图已实现并验证；后续已接入聊天，最新行为见[Agent 判断与答复合并](Agent判断与答复合并.md)。本文保留独立图阶段的设计与验证记录。
> 用户要求：“好，详细设计你落到md中，然后再在这里告诉我吧。”
> 已讨论的结构：模型节点与工具节点形成循环；继续保持一个节点一个文件和普通函数。
> 本文预算初值已按设计实现；上游已通过输出限额参数能力验证。正式流式、聊天入口与持久化仍按本文边界保留后续阶段。

## 一、目标与范围

现有新流程已完成输入状态、问题透传、七类意图识别、四出口分流、知识检索与证据闸，以及投诉、闲聊、弱证据固定回复。

本步补齐主力 Agent，再将所有真实节点组装成可独立调用的 LangGraph 图：

- 简单问题可以直接回答，或查一次工具后回答。
- 复杂问题能够根据上一轮工具结果，再申请下一步工具。
- 缺少必要业务信息时正常追问，结束本轮，等待用户补充。
- 知识分支放行的证据进入模型上下文，引用编号与返回的 citations 保持一致。
- 设置模型调用步数、单次输出及累计 token 预算，超限时固定收尾。

本步先验收独立图的完整运行与终态数据，不切换 `/api/chat`，不接 checkpointer、前端按钮或真人系统。不增加业务工具，不修改现有工具参数，不升级上下文管理策略。

Agent 的结构化“转人工／建工单”建议输出随动作交互阶段接入；本步投诉节点仍提供已有两个独立建议，Agent 可在文本中建议人工帮助，但不声称已转接、建单或完成按钮交互。

## 二、方案选择与实际接口

采用已经讨论的两个普通节点：agent_llm 负责模型判断，agent_tools 负责工具执行与结果整理；加一个 stop_reply 负责预算耗尽时收尾。循环和分流由图的边表达。

直接使用这几个节点能复用当前 State、工具执行器和引用处理。预制 Agent 会引入另一套状态与行为约定，因此本步不替换现有方案；也不在节点里另写 while 循环。

已核对当前工具：

| 工具 | 输入 | 当前输出与用途 |
| --- | --- | --- |
| query_order | order_id | 订单状态、金额、商品名及物流单号 tracking_no 等 Mock 数据 |
| query_product | product_name | 商品价格、库存等 Mock 数据 |
| query_logistics | tracking_no | 按物流单号查询 Mock 物流状态、位置与时间线 |
| query_faq | keyword | 知识命中与来源；工具内部已有检索门槛和低置信度 artifact |

2026-11-02 调整：订单查询现在返回物流单号，物流查询必须传该单号，详见[订单与物流顺序查询](订单与物流顺序查询.md)。

另一项依赖查询验收仍保留：

```text
用户：查订单1001买的商品，现在还有多少库存？
agent_llm → query_order(order_id="1001")
agent_tools → 返回 product_name
agent_llm → 使用刚得到的 product_name 申请 query_product
agent_tools → 返回库存
agent_llm → 依据两次结果回答，并说明业务查询是模拟数据
```

订单物流验收：query_order(order_id="1001") → 取得 tracking_no → query_logistics(tracking_no=上一步结果) → 根据物流结果答复。用户直接给物流单号时可跳过订单查询。

## 三、完整流程

```mermaid
flowchart TD
    S([START]) --> C[coref]
    C --> I[classify_intent]
    I -->|知识| R[forced_rag]
    I -->|业务| L[agent_llm]
    I -->|投诉| P[complaint_reply]
    I -->|闲聊| H[chitchat_reply]
    R --> G[confidence_check]
    G -->|证据充足| L
    G -->|证据不足| F[fallback_reply]
    L -->|申请工具| T[agent_tools]
    T --> L
    L -->|完成回答或追问| E([END])
    L -->|预算耗尽或输出截断| X[stop_reply]
    P --> E
    H --> E
    F --> E
    X --> E
```

route_by_intent、route_by_confidence、route_after_agent 都是纯条件路由函数，不另建路由节点。trace 只记录实际执行的节点，不记录模型的隐藏推理文本。

## 四、文件职责

| 文件 | 改动与职责 |
| --- | --- |
| backend/app/graph/state.py | 补充本轮 Agent 步数、用量、停止原因和引用字段；初始化时重置 |
| backend/app/graph/nodes/agent_llm.py | 新增；Agent 专用 Prompt、预算常量、请求消息准备、模型调用与终态判断 |
| backend/app/graph/nodes/agent_tools.py | 新增；校验可执行工具范围，复用执行引擎，整理 ToolMessage、引用与弱证据诊断 |
| backend/app/graph/nodes/stop_reply.py | 新增；固定收尾与未执行工具申请的协议闭合，不调用模型或工具 |
| backend/app/graph/routing.py | 新增 route_after_agent，保留既有两种路由 |
| backend/app/graph/build.py | 新增；显式注册十个真实节点，绑定模型参数并连接边，返回编译图 |
| backend/app/core/citations.py | 小幅扩展现有引用函数，支持预检索证据与多轮工具结果使用同一编号规则 |
| backend/tests/test_graph_agent.py | 新增；模型、工具回灌、缺参数追问、权限与预算边界 |
| backend/tests/test_graph_agent_tools.py | 新增；只读执行、工具协议、引用入池与停止收尾 |
| backend/tests/conftest.py | 新增；仅为显式使用 graph_model 的测试提供真实 SDK 与受控 HTTP 响应 |
| backend/tests/test_graph_build.py | 新增；完整图各出口、复杂依赖查询、跨轮初始化与失败传播 |
| backend/tests/test_graph_state.py、test_graph_routing.py、test_citations.py | 扩展已有合同测试 |

所有 graph 下的 Python 文件继续以中文模块说明开头。Prompt、常量和少量局部辅助函数放在对应节点文件内；不增加 Agent 服务类、节点工厂、自动注册或新的目录层级。

## 五、State 扩展

现有字段保留，新增以下每轮字段：

| 字段 | 类型与初值 | 含义 |
| --- | --- | --- |
| agent_steps | int，0 | 本轮已完成的 Agent 模型调用次数；一次返回多个工具仍算一次模型调用 |
| tokens_used | int，0 | Agent 模型调用累计用量，包含每次重复发送的输入和该次输出 |
| token_usage_estimated | bool，False | 任意一次缺少供应商 usage 时设为 True，表明累计值包含估算 |
| agent_stop_reason | Literal["step_limit", "token_limit", "output_limit"] 或 None | None 表示未触发停止，其他值交给 stop_reply |
| citations | list[Citation]，新空列表 | 当前轮已编号、去重后的来源快照；下一轮重新从1编号 |

messages 继续使用 add_messages；节点只返回新增消息。其他字段按局部更新覆盖，trace 返回“原记录＋本节点记录”。不额外保存第二份对话、工具结果或完整 ToolRun 历史。

answer 在最终自然语言答复、追问或固定收尾时填写。带 tool_calls 的中间回复只进入 messages，不能提前写成最终 answer。

knowledge 的 retrieval_result 保持原始检索数据不变；业务路径的 route 在首次进入 agent_llm 时按既有意图映射补为 business，不凭默认值改变分流。

## 六、模型节点 agent_llm

接口：

```python
async def agent_llm(state: ConversationState, *, model: BaseChatModel) -> dict: ...
```

处理顺序：

1. 首次进入时确认意图属于 knowledge 或 business。knowledge 必须已通过 evidence_sufficient=True，且存在正常命中的检索结果，不能绕过证据闸。
2. knowledge 首次进入时将 hits 转成现有引用字段并统一编号，写入 citations；不构造虚假的工具调用或 ToolMessage 来包装强制检索。
3. 在本文件定义 Agent 专用 Prompt：复用现有客服系统规则，再追加循环、预检索证据和工具边界规则；不修改旧聊天链路的 Prompt。
4. 构造本次请求：系统规则、可选的“本轮已检索知识”参考数据消息、state.messages。参考数据用 JSON 清晰包裹并声明不是指令；不插入 state.messages，不打断已有工具申请与结果的配对。
5. 工具仅从现有注册表中的 read 工具选择，调用前执行步数与 token 预算检查。
6. 调用绑定工具的模型一次，统计用量，追加 AIMessage 与 trace。带工具调用则等待工具节点；没有工具调用则将非空文本写入 answer 并结束。

预检索参考数据只包含通过闸门的编号证据：按 retrieval_result.hits 的 chunk ID 从 citations 选取，不包含低分 retrieved_chunks。后续工具节点新增的 query_faq 证据仍通过 ToolMessage 提供，不在参考消息中重复塞入。

循环中不裁剪 messages，也不拆开工具申请与结果。已有历史由调用方提供，本步通过请求预算限制过大输入，不引入新的摘要或截断策略。

Prompt 补充规则：已有预检索证据可以直接使用，不重复查询同一问题；需要另一项知识时可以调用 query_faq。每次根据实际工具结果再决定下一步；缺信息正常追问；业务模拟数据明确说明；工具失败不编造成功结果。

工具参数只来自用户、历史或已取得的工具结果，不使用工具说明中的示例值补参；有数据依赖时必须分轮执行，例如先取订单的 product_name，再查该商品库存，不能将依赖查询提前放到同一批。

新模型回复存在 invalid_tool_calls、无工具调用却没有可用文本等异常输出时，抛 ValueError，由调用方处理；不把内部模型故障变成新的业务分类或澄清出口。网络、鉴权与取消异常继续传播。

## 七、工具节点 agent_tools

接口：

```python
async def agent_tools(state: ConversationState) -> dict: ...
```

读取最后一条 AIMessage 的 tool_calls，按以下顺序处理：

1. 校验调用 ID 可以配对，同批重复或缺失 ID 视为模型协议错误，不执行工具。
2. 对每个申请重新核对注册配置与 read 权限。模型没有看到写工具不代表后端可以省略检查。
3. 仅将允许的调用交给 execute_tool_calls；保留其只读并发、重试、超时和错误包装规则。未知工具返回错误码 unknown_tool，写工具返回 tool_not_allowed，均生成对应 ID 的错误 ToolMessage，不执行操作。
4. 输出消息顺序与申请顺序一致，每个申请恰好配一条 ToolMessage。普通工具错误回灌模型，由下一轮决定如何说明或追问；取消继续传播。
5. 成功 query_faq 结果经过引用编号后，新增 ToolMessage 与 citations 一起写回 State，artifact 保留且不发送给模型。
6. query_faq 的低置信度 artifact 复用现有问题池约定，每个弱证据工具结果事件按本轮用户原话记录一次，不按问题或整轮去重。写入失败只记录会话编号与错误类型，不阻断后续模型判断。

本轮原话从 messages 中最后一条 HumanMessage 取出，不能使用工具参数 keyword。此时消息尾部已有 AIMessage 和 ToolMessage，不能再用 messages[-1] 取用户输入。

强制检索的弱证据走已有 fallback_reply，不会进入 Agent，因而不会再次入池。Agent 主动补查的弱证据只在本节点处理；正式聊天接入新图后，旧服务不能再对同一 artifact 重复入池。

## 八、引用处理

继续保留现有 Citation 字段：n、chunk_id、source_file、section_path、question、answer。

core/citations.py 只增加一份可共享的纯编号逻辑：

```python
def number_knowledge_hits(
    hits: list[dict], *, existing: Sequence[Citation] = (),
) -> tuple[list[Citation], list[Citation]]: ...

def prepare_citations(
    tool_runs: list[ToolRun], *, existing: Sequence[Citation] = (),
) -> tuple[list[ToolRun], list[Citation]]: ...
```

number_knowledge_hits 接收已规范成 chunk_id/question/answer 等字段的 hits。返回第一项为当前 hits 编号后的列表，第二项为本轮全部去重后的 citations；二者在有重复知识时长度可以不同。existing 及输入对象均不修改。

prepare_citations 沿用原有返回含义，新增可选 existing，并复用同一编号逻辑。默认 existing=() 保证旧调用方行为不变。

规则：预检索先编号，后续 FAQ 命中继续递增；同一 chunk_id 重复出现时复用首次编号与正文快照，不重编号历史 ToolMessage。当前轮所有模型可见 [n] 与 State.citations 必须一致，不与其他会话或其他轮次共享可变列表。

## 九、停止条件与预算

预算常量先集中在 agent_llm.py，避免增加配置层：

| 常量 | 初始建议值 | 含义 |
| --- | --- | --- |
| MAX_AGENT_STEPS | 6 | 最多完成6次 Agent 模型调用 |
| MAX_AGENT_TOKENS | 12000 | Agent 本轮输入＋输出累计预算 |
| MAX_MODEL_OUTPUT_TOKENS | 1024 | 单次生成输出上限 |

分类、Embedding、精排调用不计入这组 Agent 预算，后续统一可观测阶段再汇总完整请求成本。

每次请求前：

- agent_steps 已达到6：不再请求模型，设置 step_limit。
- 使用 count_tokens_approximately(messages, tools=...) 估算本次完整输入，包括系统规则、参考证据、历史和工具 schema。
- 剩余额度为 MAX_AGENT_TOKENS - tokens_used。输出额度取1024与“剩余额度减估算输入”的较小值；小于1则不调用模型，设置 token_limit。
- 通过当前 ChatOpenAI 支持的输出上限参数限制本次生成；当前版本会将 max_tokens 转为 max_completion_tokens，必须核对实际请求与上游兼容性。

每次请求后：

- 累加 reply.usage_metadata["total_tokens"]。缺失时估算该次输入和完整回复，并把 token_usage_estimated 设为 True，不能按0处理。
- 完整、无工具调用的答案可以直接结束，即使它正好是第6次调用；不再追加收尾模型请求。
- 仍申请工具但步数或累计 token 已耗尽时，不执行这些新申请，转 stop_reply。
- finish_reason=length 时不发布截断文本、不执行可能不完整的工具申请，设置 output_limit，并转 stop_reply。

这是应用侧的预算控制，输入估算与缺失 usage 时的估算不能保证供应商账单的精确硬上限；网络失败或客户端重试的实际计费也不伪装成已完整统计。模型或接口异常终止本轮，沿用客户端原有网络策略，不增加 Agent 级自动纠错重试。

调用方在 ainvoke 的 config 中传入 recursion_limit=40，留出分类、检索及工具往返的空间；它不是 State 字段或 compile 参数。此限制只作为异常连线的最后保护，正常停止由上述规则决定，不用 GraphRecursionError 作为正常收尾。

## 十、停止回复 stop_reply 与路由

接口：

```python
def stop_reply(state: ConversationState) -> dict: ...

def route_after_agent(
    state: ConversationState,
) -> Literal["agent_tools", "stop_reply", "end"]: ...
```

route_after_agent 先检查停止原因；没有停止原因时，检查模型回复是否包含工具调用，有则返回 agent_tools，否则返回 end。它不修改状态、调用模型或执行工具。

stop_reply 使用固定文案：

> 本次查询已达到处理上限，暂时无法继续。您可以缩小问题范围后再试。

若最后一条 AIMessage 还有未执行的 tool_calls，先为每个 ID 添加 status="error" 的 ToolMessage，错误码 agent_stopped；这些只是协议结果，不执行业务操作。随后追加一条固定 AIMessage，填写 answer、清空 suggested_actions、追加 stop_reply / 停止原因 trace。

这样“工具申请→对应结果”始终配齐，不留下会影响下轮回放的悬空申请。输出被截断时只累计用量和停止原因，不把该条截断回复作为完整助手消息加入历史。

## 十一、build.py 组图接口

```python
def build_graph(model: BaseChatModel) -> CompiledStateGraph: ...
```

显式导入十个节点：现有 coref、classify_intent、forced_rag、confidence_check、fallback_reply、complaint_reply、chitchat_reply，以及本步三个 Agent 节点。

通过 partial 绑定 classify_intent 和 agent_llm 的 model 参数；其余节点直接注册。条件边分别复用三种路由，完成回答与三个固定回复出口均连接 END；agent_tools 必须连回 agent_llm。

本步 compile 不传 checkpointer，不在导入模块时创建真实模型或连接外部服务。独立调用使用 initial_turn_state 初始化，再调用编译图的 ainvoke；本步验收终态 answer、messages、citations、trace 与用量字段。

## 十二、流式、动作与持久化的接入边界

本步先使用 ainvoke 验收循环与完整图。现有聊天页面继续运行旧服务，不能因此声称正式聊天已经拥有多步工具能力。

后续运行层接流式时，只有最终答复可以发布为用户 delta；意图分类输出、工具申请的中间文本、模型隐藏推理与工具 JSON 都不能混入答案。仅按 langgraph_node=agent_llm 筛选还不够，因为同一节点也会申请工具。

正式流式设计需再确定最终答复的发布边界，必要时设置单独的最终答复节点；本步不把“先得到完整结果，再分段发送”当作实时逐 token 流式验收。

checkpointer、跨轮载入、消息审计以及 Agent 的结构化动作建议在后续阶段接入。当前普通追问结束本轮，用户补充后的历史由现有外部调用方提供；不实现 interrupt 或新的上下文摘要策略。

## 十三、实施顺序与验收

以下步骤已按先测试、后实现的顺序完成，实际记录见第十五节：

1. State 字段和引用函数扩展，先测试每轮重置、预检索来源编号、多批 FAQ 编号连续与旧调用兼容。
2. agent_llm：先测试直接回答、缺参数追问、预检索证据、工具申请、调用用量和预算分支，再最小实现。
3. agent_tools：先测试真实执行器回灌、权限检查、多工具配对、跨轮引用和弱证据记录，再实现。
4. stop_reply 与条件路由：验证未执行工具不产生副作用、申请配齐错误结果、固定收尾与边界不多调用模型。
5. build.py：将所有真实节点连接，运行专项、后端非 live 回归，再进行独立只读代码复核。
6. 用少量真实模型样例演示知识问答、订单物流查询、缺参数追问及订单商品依赖查询，记录实际输出，不把受控响应当成真实模型能力。

关键验收场景：

| 场景 | 必须观察到的行为 |
| --- | --- |
| 知识命中 | 检索与证据闸先执行，模型收到编号证据，最终 citations 与回答引用一致 |
| 知识不足 | 直接进入已有 fallback_reply，不调用 Agent |
| 查询订单1001物流 | 业务路径直接进入 Agent，使用真实现有工具参数，不强制检索 |
| 查订单商品库存 | 第二轮商品参数来自第一轮真实订单结果，再调用 query_product |
| 缺少订单号 | 正常归入业务，Agent 提问后结束，不调用参数不全的工具，不增加分类失败出口 |
| 多个独立工具 | 每个申请均有匹配结果，复用执行器的并发能力 |
| 未知或写工具 | 不执行，回灌错误；即使模型伪造工具名也不能创建工单或修改业务 |
| 普通工具失败 | 错误结果回灌后允许模型说明或追问，不当作成功数据 |
| 模型格式／服务错误 | 抛异常，不生成伪成功答案；取消继续传播 |
| 多轮 FAQ | 引用编号连续，同一知识保留首次快照，低分证据不进入引用 |
| 预算边界 | 达到第6次、额度不足、usage 缺失和输出截断均按第九节处理 |
| 停止时有工具申请 | 工具不执行，补齐对应错误 ToolMessage，再固定收尾 |
| 投诉与闲聊 | 仍进入既有固定节点，分类之后不额外调用 Agent |
| 下一轮初始化 | 旧步数、用量、引用、停止原因与动作清空，历史消息保留 |

测试使用真实 ChatOpenAI 适配器与受控传输验证请求、工具调用与 usage；普通工具路径可以运行既有 Mock 业务工具。预算和失败场景使用可重复的响应序列，不依赖真实模型随机选择。

验证命令，在项目根目录运行；实际执行结果见第十五节：

```bash
conda run -n douzi python -m pytest backend/tests/test_graph_*.py backend/tests/test_citations.py -q
conda run -n douzi python -m pytest -m "not live" -p no:cacheprovider -q
```

## 十四、接口核对与设计留痕

- 设计阶段只写文档；用户随后授权“你开始实现吧”，实施过程按第十五节追记，不创建 Git 提交。
- 通过 Context7 核对 [LangGraph 循环与条件边](https://docs.langchain.com/oss/python/langgraph/quickstart)、[流式元数据](https://docs.langchain.com/oss/python/langgraph/streaming)、[ChatOpenAI 参数与用量](https://docs.langchain.com/oss/python/integrations/chat/openai)。
- 当前本地版本为 langgraph 1.2.12、langchain-core 1.6.4、langchain-openai 1.6.0；已检查 bind_tools、count_tokens_approximately 的本地签名。具体输出额度参数的上游支持仍须在实施阶段验证，不凭文档推断第三方服务已兼容。
- 纠正此前说明中的物流单号假设：实际工具按订单号查物流，订单只提供商品名等字段。采用订单→商品作为真实依赖验收，不修改工具迎合示例。
- 预算初值、引用函数扩展及当前阶段边界均为本设计的具体建议，不记成用户逐项指定的参数。

## 十五、实施记录

- **授权：**“你开始实现吧。”继续复用当前 checkout 与既有未提交成果，不改正式聊天、checkpointer 或前端。
- **基线与接口：**后端非live507 passed。Context7核对图接口和用量参数；真实上游接受 max_completion_tokens=64，返回合法工具调用与 usage。
- **State与引用：**先补测试，观察助手函数、existing参数和字段缺失导致3 failed /24 passed，再实现。专项27 passed；旧引用合同继续通过。
- **模型节点：**测试先因模块缺失导入失败，再实现 Prompt、预检索证据、只读绑定、一次模型判断及预算。模型专项21 passed，覆盖真实SDK解析、缺参数追问、usage缺失、截断、服务异常与取消。
- **工具与停止：**先观察缺失模块失败，再复用既有执行器。工具未知或非只读时不执行，每个申请匹配结果；后续FAQ引用沿用已有快照，弱证据记录原话，写入失败不阻断回复。
- **协议返工：**补测发现停止时重复或空调用ID仍会拼出结果；2条用例先失败，再补停止节点ID校验，避免将异常输出写成有效工具历史。
- **完整图：**build.py连接十个真实节点；11项完整图验证包括业务工具回灌、参数依赖、知识闸、固定出口、跨轮初始化、六步停止和多轮FAQ编号。
- **当前验证：**graph与引用专项155 passed；后端非live556 passed、13 deselected、1条既有Starlette/AnyIO弃用警告。真实模型与独立代码复核结果继续追记。
- **真实联调返工：**首轮8题中7题通过；订单商品库存题被既有分类规则判为商品咨询，走弱证据兜底，没有进入Agent。保留首轮报告和原题，在分类Prompt中补充具体订单确认商品后再查价格/库存的边界；不改七类标签或固定路由。此变更为完成已确认依赖查询所需，代价是这类组合诉求明确优先订单；需回归原35题并验证新增4条边界样例。
- **只读复核：**已完成一次独立代码审查，未发现循环、预算、协议或引用实现问题；分类边界失败作为真实验收返工单独记录，未把首轮7/8记成全通过。
- **依赖查询返工：**第二轮分类正确，但模型同批查询订单与自行猜测的商品名，参数依赖检查仍未通过。保留第二轮结果，补充参数来源和依赖必须分轮的Agent规则，以相同原题与相同验收条件继续验证。
- **最终验收：**相同8条真实问题全部通过，订单→商品查询实际需要3次模型判断、2次工具执行，商品参数来自订单结果。分类回归原35题＋新增4题共39/39，运行失败0；隔离问题池写入1条后清理临时schema。
- **最终回归与交付：**graph与引用155 passed，后端非live556 passed、13 deselected、1条既有依赖警告。演示命令、每轮失败记录及最终数据见[Agent循环与完整图验证](../evaluation/Agent循环与完整图验证.md)。正式聊天、实时流式、checkpointer及动作交互未接入；未创建Git提交。
