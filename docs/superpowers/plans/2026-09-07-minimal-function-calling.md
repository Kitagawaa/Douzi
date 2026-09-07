# 豆子客服最小 Function Calling 实施计划

**目标：** 在现有 `/api/chat` 流式聊天中接入一个 Mock 物流查询工具，跑通“模型选择工具 → 后端执行 → 结果回灌 → 模型生成最终回答”的完整链路。

**架构：** 保留现有 FastAPI、React、SSE 和内存会话结构。新增 `app/tools/business.py` 定义工具，新增 `app/core/agent.py` 负责编排；`app/api/chat.py` 只处理请求、SSE 组帧和历史保存。第一版只允许一轮工具调用。

**技术栈：** Python 3.12、FastAPI、LangChain 1.4、langchain-openai 1.6、React、TypeScript、SSE、pytest。

**设计依据：** 当前 Douzi 项目结构，以及 `C:/Users/Momoka/.codex/attachments/9283bcf3-1985-454b-ab74-16b5a04e542d/pasted-text.txt` 中的 Ch02 设计。只采用其中 Function Calling 的核心流程，不照搬数据库和完整工具基础设施。

## 全局约束

- 第一版只实现 `query_logistics` 一个工具。
- 工具只返回 Mock 数据，不连接数据库或外部业务 API。
- 工具能力接入现有 `POST /api/chat`，前端不负责选择工具。
- 第一次模型调用负责决定是否调用工具，使用 `ainvoke()` 获取完整 `tool_calls`。
- 工具结果使用 `ToolMessage` 回传模型。
- 工具调用后的最终回答使用 `astream()` 流式生成。
- 收敛调用不再绑定工具，确保最多执行一轮工具调用。
- 继续使用当前 `SessionStore` 保存用户消息和最终客服回答。
- 第一版增加 `tool` SSE 事件，React 前端在实际调用工具时显示工具徽章。
- 不增加 MySQL、SQLAlchemy、`/api/agent`、LangGraph、工具注册中心、超时重试或并行工具执行。
- 不改用其他模型或模型服务。
- 不删除现有 `/api/extract`。
- 实施过程中不创建 Git worktree、不使用子代理、不自动提交 Git。

---

## 一、最终目录结构

```text
backend/app/
├── api/
│   └── chat.py                 # 修改：接收请求、输出 SSE、保存历史
├── core/
│   ├── agent.py                # 新增：单轮 Function Calling 编排
│   ├── llm.py                  # 保持：创建 ChatOpenAI
│   ├── memory.py               # 保持：内存会话与历史裁剪
│   └── prompts.py              # 修改：补充工具使用规则
├── schemas/
│   └── chat.py                 # 保持现有请求结构
└── tools/
    ├── __init__.py             # 新增
    └── business.py             # 新增：query_logistics

backend/tests/
├── test_agent.py               # 新增：离线编排测试
├── test_tools.py               # 新增：Mock 工具测试
├── test_live_tool_call.py      # 新增：真实模型冒烟测试
├── test_chat.py                # 修改：API、SSE、历史测试
└── test_prompts.py             # 修改：工具规则测试

frontend/src/
├── api/chat.ts                 # 修改：解析 tool/delta/done SSE 事件
├── types/chat.ts               # 修改：增加工具轨迹类型
├── App.tsx                     # 修改：保存并展示本轮工具
└── styles.css                  # 修改：简单工具徽章样式
```

## 二、运行时数据流

```text
React 前端
  │ POST /api/chat
  ▼
api/chat.py
  │ 读取并裁剪 SessionStore 历史
  │ 使用 ChatPromptTemplate 生成 messages
  ▼
core/agent.py
  │ model.bind_tools([query_logistics])
  │ 第一次 ainvoke(messages)
  ├─ 没有 tool_calls ──────────────┐
  │                               │
  └─ 有 tool_calls                │
       │ 发出 tool 事件            │
       │ 执行 query_logistics      │
       │ 获得 ToolMessage          │
       │ model.astream(final_messages)
       └──────────────┬────────────┘
                      ▼
                 delta / done
                      │
                      ▼
              api/chat.py 转为 SSE
                      │
                      ▼
              React 显示徽章和回答
```

工具由后端通过 `bind_tools()` 提供给模型。模型收到的是工具名称、说明和参数 JSON Schema，不是 Python 源码，也不会直接执行函数。模型只返回调用申请，真正的工具执行和结果回灌由 `core/agent.py` 完成。

## 三、SSE 协议

### 使用工具

```text
data: {"event":"tool","name":"query_logistics","label":"查询物流"}

data: {"event":"delta","text":"您的订单 1001"}

data: {"event":"delta","text":"正在运输中。"}

data: {"event":"done"}

```

### 不使用工具

```text
data: {"event":"delta","text":"你好，请问有什么可以帮助您？"}

data: {"event":"done"}

```

第一版统一使用 `event` 字段，避免前端同时判断旧的 `delta` 字段和新的事件结构。

事件含义：

| `event` | 字段 | 含义 |
|---|---|---|
| `tool` | `name`、`label` | 本轮实际选择并准备执行的工具 |
| `delta` | `text` | 客服回答文本片段 |
| `done` | 无 | 本轮正常结束 |

异常继续沿用标准 SSE 事件：

```text
event: error
data: {"message":"模型调用失败，请稍后重试。"}

```

## 四、核心接口约定

### 1. Mock 物流工具

文件：`backend/app/tools/business.py`

```python
from langchain.tools import tool


@tool
def query_logistics(order_id: str) -> dict[str, str]:
    """根据订单号查询物流状态。"""
    return {
        "order_id": order_id,
        "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
    }
```

第一版返回固定且可预测的数据，便于证明最终答案来自工具结果。工具不得读取会话、调用模型或生成 SSE。

### 2. Agent 事件

文件：`backend/app/core/agent.py`

```python
from typing import Literal, TypedDict


class AgentEvent(TypedDict, total=False):
    event: Literal["tool", "delta", "done"]
    name: str
    label: str
    text: str
```

### 3. 单轮编排入口

准确签名为 `stream_agent_reply(model: BaseChatModel, messages: list[BaseMessage]) -> AsyncIterator[AgentEvent]`。

该函数只产生业务事件，不拼接 SSE 字符串，不写入 `SessionStore`。

## 五、详细实施任务

### Task 1：定义并测试 Mock 物流工具

**文件：**

- 新增：`backend/app/tools/__init__.py`
- 新增：`backend/app/tools/business.py`
- 新增：`backend/tests/test_tools.py`

**产出接口：**

```python
query_logistics(order_id: str) -> dict[str, str]
```

- [ ] 新建失败测试，调用 `query_logistics.invoke({"order_id": "1001"})`。
- [ ] 断言返回结果包含原始订单号 `1001`。
- [ ] 断言状态为 `运输中`、位置为 `上海转运中心`。
- [ ] 运行 `pytest tests/test_tools.py -v`，确认测试先失败。
- [ ] 使用 `@tool` 实现最小 Mock 工具。
- [ ] 再次运行测试，确认通过。

预期测试核心：

```python
def test_query_logistics_returns_mock_information() -> None:
    result = query_logistics.invoke({"order_id": "1001"})

    assert result == {
        "order_id": "1001",
        "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
    }
```

### Task 2：实现单轮 Function Calling 编排

**文件：**

- 新增：`backend/app/core/agent.py`
- 新增：`backend/tests/test_agent.py`

**依赖：**

- `query_logistics`
- LangChain `AIMessage`、`BaseMessage`、`ToolMessage`
- `BaseChatModel.bind_tools()`、`ainvoke()`、`astream()`

**产出接口：**

`stream_agent_reply(model: BaseChatModel, messages: list[BaseMessage]) -> AsyncIterator[AgentEvent]`

- [ ] 编写“没有工具调用”的 Fake 模型测试。
- [ ] 断言事件顺序为 `delta → done`，且没有 `tool` 事件。
- [ ] 编写“调用物流工具”的 Fake 模型测试。
- [ ] Fake 模型第一次返回：

```python
AIMessage(
    content="",
    tool_calls=[
        {
            "name": "query_logistics",
            "args": {"order_id": "1001"},
            "id": "call_test_1",
            "type": "tool_call",
        }
    ],
)
```

- [ ] 断言事件顺序为 `tool → delta → done`。
- [ ] 断言 `tool` 事件包含 `query_logistics` 和 `查询物流`。
- [ ] 断言第二次模型调用收到原始消息、第一次 `AIMessage` 和对应 `ToolMessage`。
- [ ] 断言 `ToolMessage.tool_call_id == "call_test_1"`。
- [ ] 断言 `ToolMessage` 内容包含 `上海转运中心`。
- [ ] 断言收敛阶段调用原始 `model.astream()`，不会再次申请工具。
- [ ] 运行 `pytest tests/test_agent.py -v`，确认测试先失败。
- [ ] 实现最小编排逻辑。
- [ ] 再次运行测试，确认通过。

核心实现顺序：

```python
model_with_tools = model.bind_tools(
    [query_logistics],
    parallel_tool_calls=False,
)
ai_message = await model_with_tools.ainvoke(messages)

if not ai_message.tool_calls:
    if ai_message.text:
        yield {"event": "delta", "text": ai_message.text}
    yield {"event": "done"}
    return

tool_call = ai_message.tool_calls[0]
yield {
    "event": "tool",
    "name": tool_call["name"],
    "label": "查询物流",
}

tool_message = await query_logistics.ainvoke(tool_call)
final_messages = [*messages, ai_message, tool_message]

async for chunk in model.astream(final_messages):
    if text := chunk.text:
        yield {"event": "delta", "text": text}

yield {"event": "done"}
```

第一版只注册一个工具，因此仅处理第一条 `tool_call`。由于同时设置 `parallel_tool_calls=False`，不会进入并行工具执行。

### Task 3：将编排接入现有聊天接口

**文件：**

- 修改：`backend/app/api/chat.py`
- 修改：`backend/tests/test_chat.py`

**输入保持不变：**

```json
{
  "session_id": "session-1",
  "message": "订单 1001 的物流到哪了？"
}
```

- [ ] 更新 Fake 模型，使其支持 `bind_tools()`、`ainvoke()` 和 `astream()`。
- [ ] 更新普通聊天测试，断言响应包含 `delta` 和 `done` 事件。
- [ ] 新增工具聊天测试，断言响应先出现 `tool`，随后出现 `delta` 和 `done`。
- [ ] 断言工具聊天结束后，`SessionStore` 只保存用户问题和最终客服回答。
- [ ] 断言工具申请 `AIMessage` 和 `ToolMessage` 不写入当前会话历史。
- [ ] 运行 `pytest tests/test_chat.py -v`，确认测试先失败。
- [ ] 将 `chat.py` 中直接调用 `model.astream(messages)` 改为遍历 `stream_agent_reply(model, messages)`。
- [ ] `chat.py` 使用 `json.dumps(event, ensure_ascii=False)` 将 `AgentEvent` 包装成 SSE。
- [ ] 累积所有 `delta.text`，用于生成最终 `AIMessage` 并写入内存。
- [ ] 收到 `done` 后结束本轮，不再使用旧的 `data: [DONE]`。
- [ ] 异常时记录完整日志并发送 `event: error`。
- [ ] 再次运行测试，确认通过。

### Task 4：补充工具使用提示词

**文件：**

- 修改：`backend/app/core/prompts.py`
- 修改：`backend/tests/test_prompts.py`

- [ ] 新增失败测试，断言客服 System Prompt 包含物流工具使用原则。
- [ ] 明确规定：具体物流状态应通过工具查询。
- [ ] 明确规定：没有订单号时先向用户询问订单号。
- [ ] 明确规定：只能依据工具结果回答，不得编造物流信息。
- [ ] 删除或改写“当前无法查询真实物流信息”这一旧约束，避免与工具能力矛盾。
- [ ] 运行 `pytest tests/test_prompts.py -v`，确认测试先失败。
- [ ] 修改 Prompt 并再次运行测试，确认通过。

建议新增约束：

```text
- 用户询问具体订单的物流状态时，使用物流查询工具。
- 缺少订单号时，先向用户询问订单号，不要猜测。
- 工具返回的数据是本次查询依据，不得编造工具没有提供的信息。
```

### Task 5：前端解析新 SSE 事件

**文件：**

- 修改：`frontend/src/types/chat.ts`
- 修改：`frontend/src/api/chat.ts`
- 修改：`frontend/src/App.tsx`
- 修改：`frontend/src/styles.css`

**事件类型：**

```typescript
type ChatStreamEvent =
  | { event: "tool"; name: string; label: string }
  | { event: "delta"; text: string }
  | { event: "done" };
```

- [ ] 在 `types/chat.ts` 中定义 SSE 事件联合类型。
- [ ] 修改 `api/chat.ts`，逐帧解析 `tool`、`delta` 和 `done`。
- [ ] `tool` 事件只更新本轮助手消息的工具轨迹，不拼接进正文。
- [ ] `delta` 事件继续逐段拼接正文。
- [ ] `done` 事件结束加载状态。
- [ ] 在助手消息类型中增加可选的工具信息。
- [ ] `App.tsx` 仅在工具信息存在时显示徽章。
- [ ] 工具徽章文案显示 `🔧 查询物流`，不展示内部参数和 Mock 数据。
- [ ] 在 `styles.css` 中增加一段简单的灰色小徽章样式，不重做页面设计。
- [ ] 执行 `npm run build`，确认 TypeScript 和 Vite 构建通过。

前端判断原则：

```tsx
{message.tool && (
  <span className="tool-badge">🔧 {message.tool.label}</span>
)}
```

没有收到 `tool` 事件时，`message.tool` 不存在，因此不渲染任何徽章。

### Task 6：运行全部离线验证

**后端：**

- [ ] 在 `backend` 目录运行：

```powershell
pytest -m "not live" -v
```

- [ ] 确认工具、编排、聊天、历史、Prompt、结构化提取及健康检查全部通过。
- [ ] 确认离线测试不会请求真实模型。
- [ ] 确认测试输出不会包含 `.env` 或 API Key。

**前端：**

- [ ] 在 `frontend` 目录运行：

```powershell
npm run build
```

- [ ] 确认 TypeScript 编译及 Vite 构建通过。

### Task 7：真实模型 Tool Calling 冒烟测试

**文件：**

- 新增：`backend/tests/test_live_tool_call.py`

**运行开关：**

```powershell
$env:RUN_LIVE_TESTS="1"
```

- [ ] 添加 `pytest.mark.live`，默认情况下跳过真实请求。
- [ ] 第一项测试直接调用 `model.bind_tools([query_logistics]).ainvoke(messages)`。
- [ ] 提问“订单 1001 的物流到哪了？”。
- [ ] 断言 `ai_message.tool_calls` 非空。
- [ ] 断言工具名为 `query_logistics`。
- [ ] 断言参数中的 `order_id` 为 `1001`。
- [ ] 第二项测试请求真实 `/api/chat`。
- [ ] 断言 SSE 中出现 `tool`、`delta`、`done`。
- [ ] 断言工具事件名称为 `query_logistics`。
- [ ] 断言最终回答包含 `1001` 或 `上海转运中心`。

运行：

```powershell
pytest tests/test_live_tool_call.py -v
```

如果真实模型没有返回标准 `tool_calls`：

1. 停止后续工具扩展。
2. 保存实际响应结构和错误日志，但不得记录 API Key。
3. 核对当前上游及模型的 Tool Calling 支持情况。
4. 向用户说明阻塞点。
5. 未经用户确认，不更换模型、不更换平台，也不使用 Prompt 模拟工具调用。

### Task 8：浏览器手动验收

- [ ] 启动后端：

```powershell
cd C:\Users\Momoka\Desktop\Douzi\backend
conda activate douzi
python main.py
```

- [ ] 启动前端：

```powershell
cd C:\Users\Momoka\Desktop\Douzi\frontend
npm run dev
```

- [ ] 发送普通消息“你好”，确认能够正常回答且不显示工具徽章。
- [ ] 发送“订单 1001 的物流到哪了？”，确认显示 `🔧 查询物流`。
- [ ] 确认最终回答包含 Mock 物流信息。
- [ ] 再发送一个追问，确认内存会话仍能接住上轮最终回答。
- [ ] 刷新页面后的表现保持现状；本阶段不增加会话持久化能力。

## 六、完成标准

- `query_logistics` 使用 LangChain `@tool` 定义。
- 工具定义通过 `bind_tools()` 提供给模型。
- 模型能够自行决定是否调用工具。
- 后端而不是模型负责执行 Python 工具。
- 工具结果通过具有匹配 `tool_call_id` 的 `ToolMessage` 回灌。
- 每轮最多执行一次工具调用。
- 工具调用后的最终回答保持流式输出。
- 普通回答不显示工具徽章。
- 物流查询显示 `🔧 查询物流`。
- 内存会话只保存用户消息和最终客服回答。
- 后端全部离线测试通过。
- 前端生产构建通过。
- 真实模型冒烟结果明确。
- 没有引入数据库或其他超出范围的基础设施。

## 七、已知取舍

1. 第一次模型调用使用 `ainvoke()` 才能简单、可靠地获得完整 `tool_calls`。因此没有调用工具时，普通回答会作为一个完整的 `delta` 事件返回；调用工具后的最终回答仍逐 Token 流式返回。
2. Mock 工具返回固定数据，只用于验证 Function Calling 链路，不代表真实物流查询。
3. 当前只支持一个工具和一次调用。增加更多工具时再引入工具列表或名称映射，不提前建立注册中心。
4. 工具过程消息不写入 `SessionStore`，跨轮只保留用户问题和最终回答；完整工具轨迹留待数据库阶段处理。
5. 前端只显示工具名称徽章，不展示参数、调用 ID 或工具原始结果。
