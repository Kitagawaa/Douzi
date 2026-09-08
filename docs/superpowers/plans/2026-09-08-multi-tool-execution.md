# 豆子客服多工具执行架构实施计划

**目标：** 将当前只支持物流查询的 Function Calling MVP，扩展为支持订单、商品、物流三个内置 Mock 查询工具的可扩展工具链，并建立统一注册、执行和错误回灌机制。

**架构：** 保留现有 FastAPI、React、SSE、内存会话和单轮 Function Calling。工具定义放在 `tools/builtin/`；Mock 数据放在 `business.py`；`registry.py` 维护工具白名单及元数据；`engine.py` 负责执行单次工具调用；`core/agent.py` 负责整轮编排。

**技术栈：** Python 3.12、FastAPI、LangChain、Pydantic、React、TypeScript、SSE、pytest、Node test runner。

## 一、范围与边界

本阶段实现：

- `query_order`、`query_product`、`query_logistics` 三个内置查询工具。
- 相同输入产生相同 Mock 数据。
- 工具注册、模型可见参数 Schema、中文标签和执行策略。
- 参数校验、超时、有限重试和错误回灌。
- 同一轮处理模型返回的全部 `tool_calls`。
- 多个只读工具并发执行，结果按照原始调用顺序回灌。
- 前端显示本轮全部工具徽章。
- 最终回答阶段不再绑定工具，保持单轮收敛。

本阶段不实现：

- MySQL、SQLAlchemy 和数据库会话持久化。
- `query_faq`、`create_ticket`。
- 真实 `conversation_id` 数据库主键。
- `/api/agent` 非流式接口。
- MCP、权限确认、审计日志和动态目录扫描。

## 二、目标目录结构

```text
backend/app/
├── core/
│   ├── agent.py                  # 整轮 Function Calling 编排
│   └── prompts.py                # 三种工具的选择及回答规则
└── tools/
    ├── __init__.py
    ├── business.py               # 可复现 Mock 数据纯函数
    ├── engine.py                 # 单次工具执行引擎
    ├── registry.py               # 工具白名单、Schema、标签、策略
    └── builtin/
        ├── __init__.py
        ├── orders.py             # query_order、query_product
        └── logistics.py          # query_logistics

frontend/src/
├── api/chat-message.ts           # 将流事件应用到消息状态
├── types/chat.ts                 # 多工具轨迹类型
└── App.tsx                       # 渲染多个工具徽章
```

`builtin` 表示在当前应用进程内直接执行的 Python 工具。未来接入 MCP 时，可与外部工具来源明确区分。

## 三、核心接口

### 1. 工具注册信息

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    json_schema: dict
    tool: BaseTool
    label: str
    permission: Literal["read", "write"]
    timeout: float = 5.0
    max_retries: int = 1
```

注册表提供：

```python
register(tool: BaseTool, label: str, ...) -> None
get_all_tools() -> list[BaseTool]
get_tool_spec(name: str) -> ToolSpec | None
```

注册表使用一个保持插入顺序的字典保存工具，名称必须唯一。`register()` 从内置 LangChain 工具自动提取名称、描述和模型可见 Schema，调用方不重复填写。

### 2. 工具执行结果

```python
@dataclass
class ToolRun:
    tool_call_id: str
    name: str
    ok: bool
    tool_message: ToolMessage
    status: str
    retry_count: int = 0
    duration_ms: int = 0
```

执行入口：

```python
async def execute_tool_calls(
    tool_calls: list[dict],
) -> list[ToolRun]:
    ...
```

`ToolRun` 为后续完整工具轨迹、数据库记录和 `/api/agent` 提供稳定的数据结构。

## 四、实施任务

### Task 1：整理三个内置 Mock 工具

**文件：**

- 修改：`backend/app/tools/business.py`
- 新增或修改：`backend/app/tools/builtin/orders.py`
- 新增或修改：`backend/app/tools/builtin/logistics.py`
- 修改：`backend/tests/test_tools.py`

要求：

- `business.py` 只包含纯数据函数，不依赖 LangChain、SSE、模型或会话。
- `query_order` 返回订单号、状态、金额、下单时间和商品名。
- `query_product` 返回商品名、价格、库存和规格。
- `query_logistics` 返回订单号、状态、当前位置、预计送达和时间线。
- 三个 `@tool` 使用异步函数。
- 参数直接在各工具函数上使用 `Annotated + Field` 提供校验和模型可见说明。
- 空订单号和空商品名被参数校验拦截。
- 相同输入多次调用结果完全一致。

验证：

```powershell
& 'C:/Users/Momoka/miniconda3/envs/douzi/python.exe' -m pytest backend/tests/test_tools.py -v -p no:cacheprovider
```

### Task 2：完善工具注册表

**文件：**

- 修改：`backend/app/tools/registry.py`
- 新增：`backend/tests/test_tool_registry.py`

要求：

- 显式注册三个内置工具，不实现自动目录扫描。
- 保存工具对象、名称、描述、模型可见 Schema、中文标签、权限、超时和重试策略。
- 当前三个工具均标记为 `read`。
- 默认超时 5 秒，临时故障最多额外重试一次。
- 注册顺序固定为订单、商品、物流。
- 重名工具在启动或测试时明确失败，不能静默覆盖。

### Task 3：实现统一工具执行引擎

**文件：**

- 将：`backend/app/tools/infra.py`
- 改为：`backend/app/tools/engine.py`
- 将：`backend/tests/test_tool_infra.py`
- 改为：`backend/tests/test_tool_engine.py`

执行管线：

```text
查找工具
  → 校验模型参数
  → 设置工具超时
  → 执行
  → 对临时故障有限重试
  → 格式化结果
  → 返回 ToolRun
```

错误策略：

| 情况 | 行为 |
|---|---|
| 未知工具 | 返回失败 `ToolRun`，不抛到 API 层 |
| 参数错误 | 返回失败 `ToolRun`，不重试 |
| 超时、连接错误 | 按 `ToolSpec.max_retries` 有限重试 |
| 普通业务或程序异常 | 返回失败 `ToolRun`，不重试 |
| `CancelledError` | 继续向外传播，不吞掉取消信号 |

失败内容不得包含内部异常详情、凭据或堆栈。成功和失败的 `ToolMessage.tool_call_id` 必须与模型原始调用一致。

### Task 4：调整 Agent 多工具编排

**文件：**

- 修改：`backend/app/core/agent.py`
- 修改：`backend/tests/test_agent.py`

要求：

- 第一次模型调用绑定 `registry.get_all_tools()`。
- 无工具调用时，直接产生 `delta → done`。
- 有工具调用时，为每条调用产生一个 `tool` 事件。
- 所有工具调用均通过 `engine.execute_tool_calls()`。
- 多个只读工具使用 `asyncio.gather()` 并发执行。
- `gather()` 返回结果顺序与输入调用顺序一致，按此顺序追加 `ToolMessage`。
- 工具失败也回灌模型，由模型如实说明失败。
- 最终回答调用原始 `model.astream()`，不再次 `bind_tools()`。
- 会话历史继续只保存用户问题和最终回答。

预期事件：

```text
tool(query_order)
tool(query_logistics)
tool(query_product)
delta(...)
done
```

工具事件应在实际执行开始前发出，使前端等待期间能及时显示状态。

### Task 5：更新 Prompt 和前端多工具轨迹

**文件：**

- 修改：`backend/app/core/prompts.py`
- 修改：`backend/tests/test_prompts.py`
- 修改：`frontend/src/types/chat.ts`
- 修改：`frontend/src/api/chat-message.ts`
- 修改：`frontend/src/App.tsx`
- 修改：`frontend/tests/chat-message.test.mjs`

Prompt 规则：

- 订单状态、金额、下单时间和商品名使用 `query_order`。
- 商品价格、库存和规格使用 `query_product`。
- 物流状态、位置和时间线使用 `query_logistics`。
- 缺少订单号或商品名时先询问，不猜测。
- 工具失败时如实说明，不编造结果。
- 明确查询结果为 Mock 演示数据。

前端要求：

- `ChatMessage` 保存 `tools?: ChatTool[]`。
- 每次收到 `tool` 事件追加徽章，不覆盖已有工具。
- 多个徽章按事件顺序显示。
- 普通回答不显示徽章。
- 工具执行期间继续显示“正在思考…”。
- Markdown 渲染保持不变。

### Task 6：完整验证

后端离线测试：

```powershell
& 'C:/Users/Momoka/miniconda3/envs/douzi/python.exe' -m pytest -m 'not live' -v -p no:cacheprovider
```

前端验证：

```powershell
cd frontend
node --test tests/*.test.mjs
npm run build
npm run lint
```

真实模型验证：

```powershell
$env:RUN_LIVE_TESTS='1'
& 'C:/Users/Momoka/miniconda3/envs/douzi/python.exe' -m pytest backend/tests/test_live_tool_call.py -v -p no:cacheprovider
```

真实模型分别验证：

- “订单 1001 的金额和下单时间”选择 `query_order`。
- “猫爬架的价格、库存和规格”选择 `query_product`。
- “订单 1001 的物流到哪了”选择 `query_logistics`。
- 组合提问允许返回多个工具调用；若模型只返回部分调用，应记录真实结果，不用 Prompt 模拟工具选择。

浏览器验收：

- 三种单工具问题分别显示正确中文徽章。
- 组合问题显示本轮全部工具徽章。
- 综合回答包含对应工具结果。
- Markdown 加粗和列表正常。
- 普通聊天不显示工具徽章。

## 五、完成标准

- 三个工具位于 `tools/builtin/`，Mock 数据位于 `business.py`。
- `registry.py` 是可用工具及元数据的唯一来源。
- `engine.py` 是执行工具调用的唯一入口。
- `agent.py` 不导入或直接执行具体业务工具。
- 参数校验、超时、重试和错误回灌均有离线测试。
- 多工具结果以模型原始调用顺序回灌。
- 收敛阶段不绑定工具，维持单轮边界。
- 前端支持多个工具徽章。
- 后端离线测试、前端测试、构建和 lint 通过。
- 三种工具的真实模型选择结果明确，浏览器组合查询可用。

## 六、后续阶段

完成本计划后，再单独制定数据库阶段计划：

1. MySQL、SQLAlchemy 异步连接和四张表。
2. Repository 数据访问层。
3. `query_faq` 关键词查表。
4. `create_ticket`、可信 `conversation_id` 注入和写操作策略。
5. 数据库会话轨迹、共享编排核心和 `/api/agent` 非流式接口。
6. 标注样例评估，以及 FAQ 字面检索漏召回记录。
