# 数据库聊天会话接入 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `/api/chat` 从内存会话迁移到 PostgreSQL，并实现浏览器保存会话编号、30 分钟内续聊、超时后自动创建新会话。

**Architecture:** 前端在 `localStorage` 保存长期 `user_id` 和当前 `conversation_id`。后端是会话生命周期的唯一裁决方：校验会话归属与最后活动时间，沿用有效会话或关闭超时会话并创建新会话；聊天历史从 `messages` 表读取，用户消息和最终助手回答写回数据库。

**Tech Stack:** FastAPI、SQLAlchemy asyncio、PostgreSQL、LangChain Messages、React、TypeScript、SSE、pytest、Node test runner

**Spec:** 本计划即本阶段约定；承接 `docs/superpowers/plans/2026-09-08-multi-tool-execution.md`

## Global Constraints

- `user_id` 与 `conversation_id` 均保存在浏览器 `localStorage`。
- 会话超时时间固定为 30 分钟，以 `conversations.updated_at` 为准。
- 未超时的会话继续使用原 `conversation_id`。
- 超时后将旧会话标记为 `已结束`，创建新会话，并通过 SSE 返回新 `conversation_id`。
- 后端必须校验 `conversation_id` 属于当前 `user_id`。
- 每次有效请求都刷新当前会话的 `updated_at`。
- 工具调用按 `user → assistant(tool_calls) → tool(tool_call_id) → assistant(final)` 完整持久化；跨轮上下文只回放 `user` 和最终 `assistant`。
- 本阶段不实现历史会话列表、历史气泡回显、新对话按钮、登录系统、FAQ 或工单工具。

---

### Task 1：会话生命周期 Repository

**Files:**
- Modify: `backend/app/db/conversation_repository.py`
- Test: `backend/tests/test_conversation_repository.py`

**Interfaces:**
- Produces: `resolve_conversation(user_id: str, conversation_id: int | None) -> Conversation`
- Produces: `touch_conversation(conversation_id: int) -> None`

- [x] **Step 1: 写失败测试**

覆盖三条路径：编号为空时创建；30 分钟内沿用；超过 30 分钟时结束旧会话并创建新会话。另测会话不属于当前用户时抛出 `PermissionError`。

- [x] **Step 2: 运行测试并确认失败**

```powershell
python -m pytest backend/tests/test_conversation_repository.py -v -p no:cacheprovider
```

预期：因 `resolve_conversation` 尚不存在而失败。

- [x] **Step 3: 实现最小生命周期逻辑**

```python
CONVERSATION_TIMEOUT = timedelta(minutes=30)

async def resolve_conversation(
    user_id: str,
    conversation_id: int | None,
) -> Conversation:
    """沿用有效会话，或关闭超时会话并创建新会话。"""
```

超时判断使用带时区 UTC 时间；关闭旧会话与创建新会话放在同一事务中。沿用会话时更新 `updated_at`。

- [x] **Step 4: 运行 Repository 测试**

预期：全部通过，并在测试结束后清理测试数据。

---

### Task 2：聊天请求与会话事件协议

**Files:**
- Modify: `backend/app/schemas/chat.py`
- Modify: `frontend/src/types/chat.ts`
- Test: `backend/tests/test_chat.py`
- Test: `frontend/tests/chat.test.mjs`

**Interfaces:**
- Consumes: `resolve_conversation(user_id, conversation_id)`
- Produces request: `{ user_id: string, conversation_id: number | null, message: string }`
- Produces SSE event: `{ event: "conversation", conversation_id: number }`

- [x] **Step 1: 写失败测试**

断言 `ChatRequest` 接受 `user_id`、可空 `conversation_id` 和 `message`；前端类型接受 `conversation` 事件。

- [x] **Step 2: 运行测试并确认旧的 `session_id` 协议导致失败**

```powershell
python -m pytest backend/tests/test_chat.py -v -p no:cacheprovider
cd frontend
node --test tests/chat.test.mjs
```

- [x] **Step 3: 修改前后端协议类型**

```python
class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1)
    conversation_id: int | None = Field(default=None, gt=0)
    message: str = Field(min_length=1)
```

前端 `ChatStreamEvent` 增加 `conversation` 类型和 `conversation_id` 字段。API 每次请求都先发送实际采用的会话编号，使前端无条件覆盖本地旧编号；Agent 内部事件类型保持不变。

- [x] **Step 4: 运行协议测试并确认通过**

---

### Task 3：`/api/chat` 使用数据库历史

**Files:**
- Modify: `backend/app/api/chat.py`
- Modify: `backend/app/core/memory.py`，移除不再使用的 `SessionStore`，保留 `trim_history`
- Test: `backend/tests/test_chat.py`
- Test: `backend/tests/test_memory.py`

**Interfaces:**
- Consumes: `resolve_conversation`、`add_message`、`list_messages`
- Produces: 数据库驱动的 LangChain 历史消息列表

- [x] **Step 1: 写失败测试**

使用替身 Repository 验证：API 先解析会话并发送 `conversation` 事件；历史来自 `list_messages`；用户消息在模型调用前保存；成功结束时保存最终助手回答。

- [x] **Step 2: 运行测试并确认当前 `SessionStore` 行为导致失败**

```powershell
python -m pytest backend/tests/test_chat.py backend/tests/test_memory.py -v -p no:cacheprovider
```

- [x] **Step 3: 替换内存存储**

数据库中的 `role=user` 转换为 `HumanMessage`，`role=assistant` 转换为 `AIMessage`。读取后继续调用现有 `trim_history()`，工具选择、执行及 SSE 文本流保持不变。

- [x] **Step 4: 处理完成与失败边界**

只有收到 Agent 的 `done` 事件才保存最终 assistant 内容；模型失败时保留已写入的用户消息并返回现有 SSE error。

- [x] **Step 5: 运行后端测试并确认通过**

---

### Task 4：前端保存用户和当前会话

**Files:**
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/api/chat-message.ts`
- Modify: `frontend/src/types/chat.ts`
- Test: `frontend/tests/chat-message.test.mjs`
- Test: `frontend/tests/chat.test.mjs`

**Interfaces:**
- Consumes SSE event: `{ event: "conversation", conversation_id: number }`
- Produces localStorage keys: `douzi-user-id`、`douzi-conversation-id`

- [x] **Step 1: 写失败测试**

验证首次请求发送 `conversation_id: null`；收到 conversation 事件后保存编号；后续请求携带该编号。

- [x] **Step 2: 运行测试并确认失败**

```powershell
cd frontend
node --test tests/*.test.mjs
```

- [x] **Step 3: 实现本地标识管理**

首次访问用 `crypto.randomUUID()` 创建 `user_id` 并写入 localStorage。`conversation_id` 不存在时发送 `null`；收到后端事件后更新 ref 和 localStorage。移除旧的 `sessionStorage` 随机会话逻辑。

- [x] **Step 4: 运行前端测试、构建和 lint**

```powershell
node --test tests/*.test.mjs
npm run build
npm run lint
```

---

### Task 5：真实数据库验收

**Files:**
- Test: `backend/tests/test_conversation_repository.py`
- Modify: `README.md`（只补充本地验证命令）

- [x] **Step 1: 运行全量离线测试**

```powershell
python -m pytest -m "not live" -v -p no:cacheprovider
```

- [x] **Step 2: 启动前后端并完成浏览器验收**

验证第一次发消息得到新编号；刷新页面后继续使用相同编号；手工把数据库 `updated_at` 改到 30 分钟以前后再次发送，后端返回新编号且旧会话状态为 `已结束`。

- [x] **Step 3: 检查数据库内容**

确认 `conversations` 中存在新旧两次会话，`messages` 按所属会话保存用户和最终助手消息，测试产生的数据可明确识别。

---

### Task 6：工具调用轨迹持久化

**Files:**
- Modify: `backend/app/core/agent.py`
- Modify: `backend/app/services/chat.py`
- Test: `backend/tests/test_agent.py`
- Test: `backend/tests/test_chat.py`

- [x] **Step 1: Agent 输出工具申请和工具结果内部事件**
- [x] **Step 2: Chat Service 按协议顺序保存完整轨迹**
- [x] **Step 3: 跨轮上下文过滤工具申请和工具结果**
- [x] **Step 4: 使用真实 PostgreSQL 验证四行消息及调用编号关联**
