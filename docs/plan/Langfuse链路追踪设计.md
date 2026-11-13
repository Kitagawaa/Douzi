# Langfuse 链路追踪设计

> 设计已进入实施，验收结果见[开发记录](../../dev-notes/可观测性与数据飞轮.md)。

## 目标

在自托管 Langfuse 中点开一次 Douzi 聊天请求，看到执行过的图节点、实际发送的 Prompt、检索证据、工具调用、模型 token 和各步耗时。打开同一个会话，可以顺着原始用户消息找到暂停前和恢复后的两段执行。首版提供意图和用量字段，供后续按意图统计。

## 一次请求怎么记录

```text
会话 42
└─ 用户原始消息 105「我想退货」
   ├─ trace A：发起请求
   │  └─ 根 span：chat.start
   │     ├─ 指代补全
   │     ├─ 意图识别 → 退款退货
   │     └─ 等待选单 → paused
   └─ trace B：恢复请求
      └─ 根 span：chat.resume
         ├─ 读取选中订单
         ├─ 知识检索 → 候选原文与精排分数
         └─ Agent → 答复落库 → success
```

| 概念 | 在 Douzi 中的来源和用途 |
| --- | --- |
| `ConversationState` | 图的运行数据。节点读写消息、意图、检索结果和答复，检查点负责在暂停后恢复这些数据。现有 `state["trace"]` 继续供节点摘要日志读取。 |
| `thread_id` | 已有 LangGraph 检查点键，格式为 `conversation:<conversation_id>`。发起和恢复使用同一个键。 |
| `session_id` | Langfuse 的会话分组键，使用同样的 `conversation:<conversation_id>` 字符串。首条消息解析或创建数据库会话后就有来源，后续沿用该会话编号。 |
| `turn_id` | 本轮原始用户消息的数据库主键。首段在用户消息入库后写进 State，随检查点留到恢复段。选单和确认消息有各自的主键，恢复时读取检查点中的原始编号。 |
| `trace_id` | Langfuse SDK 为每次图执行请求生成的追踪编号。一轮有暂停恢复时，按 `session_id` 和 `turn_id` 找齐多条 trace。 |
| 根 span 和子 span | 根 span 是这次执行记录的最外层，在共用入口创建。图节点、模型调用和工具执行形成它下面的子记录，各自记录开始时间和结束时间。 |

新请求重置 `turn_id`，恢复请求沿用已保存的值。兼容字段缺失的旧检查点，保留会话分组并省略这一条 trace 的 `turn_id`。用户等待选单或确认的时间位于两条 trace 之间。

## 接入点与记录内容

1. **配置和生命周期**　由现有 Settings 读取 `LANGFUSE_BASE_URL`、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`。三项齐备时每个后端进程初始化一个客户端和回调。地址显式指向自托管服务，密钥通过环境注入并从配置日志中隐藏。独立 Compose 部署 Langfuse，建议本地 UI 映射到宿主机 `3001`，避开前端的 `3000`。后端容器使用可达的内部服务地址，宿主机运行后端时使用宿主机映射地址。按自托管服务与 Python SDK 的兼容矩阵锁定版本。
2. **统一挂回调**　在 `build_graph` 的编译返回点为编译图绑定一次 `CallbackHandler`。正式聊天和恢复执行共用该构建路径。回调沿图执行上下文覆盖节点和内部 LangChain 调用。验收发现个别异步调用缺少父子关联时，在对应调用点传递已有配置。
3. **建立并关闭根 span**　在 `_stream_turn` 创建根 span，覆盖图执行和最终答复落库。根记录带会话分组、`turn_id`、发起或恢复类型、最终状态及总耗时。聊天服务收到 `interrupt` 时直接写 `paused`，答复落库并收到 `done` 后写 `success`。超时或异常记 `error`，客户端断开记 `cancelled`。
4. **记录意图**　分类节点得到结果后直接写 `intent-tagged` 事件，附带意图标签与置信度。恢复请求使用检查点里的意图记录同样的事件。Langfuse 将事件上的意图标签和元数据归到本次 trace。

| 观察对象 | 应能看到 |
| --- | --- |
| 图节点 | 节点名称、顺序、状态和耗时。固定话术、路由和证据闸用节点结果说明走了哪条分支。 |
| 模型调用 | 实际提交的模型消息、返回内容、模型名、输入与输出 token、耗时。包括指代补全、意图识别、检索扩词和 Agent 中实际触发的调用。 |
| 检索 | 在检索节点查看总耗时、检索状态、候选原文及精排分数。在证据闸节点查看放行或兜底结果。低分时检索节点输出保留过滤前的候选。 |
| 工具 | 在回调记录中查看工具名称、脱敏后的参数与结果、单次执行耗时。执行器的最终状态和重试次数查看现有工具审计。 |

观测输入和输出在发送前统一脱敏，剔除凭证、认证头和个人敏感字段。检索记录取当前判断使用的片段和分数。应用日志继续使用已有摘要，Langfuse 的内容保存在自托管服务中。

## 用量与故障口径

- token 以供应商实际返回的 usage 为准，缺失时标为未知。对流式调用保留最后一份累计用量，按每次模型调用计一次。节点和根记录用于定位，汇总以模型调用记录为准。现有 State 中的 Agent 用量与估算字段继续服务现有逻辑。
- 意图识别在同一个请求里先消耗 token，之后才得到意图。意图事件给整条 trace 加上标签，分类调用也归到对应意图。恢复请求沿用同一意图，按请求对账时分别保留两段用量，按轮对账时按 `turn_id` 合并。
- 本次口径覆盖图内模型调用。图外的后台摘要单独核算。追踪异步批量上报，进程正常退出时由生命周期收尾。缺少配置或上报失败时，聊天继续沿现有流式路径执行。

## 代码落点

- [配置](/Users/Admin/Douzi/backend/app/common/config.py)和[后端入口](/Users/Admin/Douzi/backend/main.py)负责启用条件、进程级初始化与退出收尾。
- [图构建](/Users/Admin/Douzi/backend/app/graph/build.py:139)负责挂回调，[聊天服务](/Users/Admin/Douzi/backend/app/services/chat.py:241)负责请求根记录、暂停恢复和答复落库状态，[分类节点](/Users/Admin/Douzi/backend/app/graph/nodes/classify_intent.py:89)直接记录意图。
- [图状态](/Users/Admin/Douzi/backend/app/graph/state.py)携带原始用户消息编号，供发起和恢复的两条 trace 关联。

## 验收清单

- [ ] **商品咨询**　点开一条真实请求，看到意图、实际 Prompt、检索候选及精排分数、回答用量和节点耗时。另用一道库外题核对兜底路径和过滤前的低分证据。
- [ ] **订单物流**　看到实际调用的工具顺序、参数、返回和单次耗时。通过工具审计查看最终状态与重试计数。
- [ ] **选单和工单确认**　首段状态为暂停，恢复段各有独立 trace。两段的会话、原始消息编号和意图相同。下一轮原始消息编号更新。
- [ ] **意图用量**　对照模型返回的用量，核对分类调用本身、Agent 的多次调用以及恢复段用量各算一次。
- [ ] **配置与故障**　缺配置时照常聊天。关闭 Langfuse 或模拟上报异常后，确认流式答复与落库仍能完成。检查暂停、断连和落库失败的 trace 状态。
- [ ] **脱敏**　在测试请求中带入模拟敏感字段，检查 trace 中的 Prompt、工具结果和根记录只保留允许展示的内容。

## 接口资料

已用 Context7 核对 LangGraph 的暂停恢复方式、Langfuse 的回调接入和自托管兼容矩阵。实施前按锁定版本再核对构造参数、元数据写入、脱敏和退出刷新接口。[LangGraph 暂停恢复](https://docs.langchain.com/oss/python/langgraph/interrupts) · [Langfuse 回调](https://langfuse.com/integrations/frameworks/langchain) · [Langfuse 兼容矩阵](https://langfuse.com/self-hosting/upgrade/versioning)

## 本地演示

自托管服务使用 Langfuse `3.218.0`，后端依赖固定为 Python SDK `4.18.0`。在项目根目录生成并保留同一份部署凭证，然后启动服务。

```bash
mkdir -p .local/langfuse
if [ ! -f .local/langfuse/.env ]; then
  (
    umask 077
    for key in DB_PASSWORD SALT ENCRYPTION_KEY CLICKHOUSE_PASSWORD REDIS_PASSWORD MINIO_PASSWORD NEXTAUTH_SECRET; do
      printf 'LANGFUSE_%s=%s\n' "$key" "$(openssl rand -hex 32)"
    done > .local/langfuse/.env
  )
fi
```

本地登录邮箱是 `douzi@example.com`，密码是 `douzi123`，直接写在 `compose.langfuse.yaml`。启动时，Langfuse 会初始化 Douzi 组织和登录账号。

```bash
docker compose --env-file .local/langfuse/.env -f compose.langfuse.yaml up -d
```

打开本地 Langfuse，用配置中的邮箱和密码登录。为 Douzi 创建项目后，在 `backend/.env` 设置项目的 `LANGFUSE_PUBLIC_KEY` 和 `LANGFUSE_SECRET_KEY`，将 `LANGFUSE_BASE_URL` 填为 `http://127.0.0.1:3001`。以下命令从项目根目录运行。知识问答使用已完成导入和向量化的知识库。 [本地 Langfuse](http://localhost:3001)

```bash
docker compose up -d postgres milvus-standalone
conda activate douzi
cd backend
python -m pip install -r requirements.txt
python -m alembic upgrade head
python main.py
```

向正在运行的后端发一条请求，再在 Langfuse 的追踪列表打开对应的 `chat.start`。

```bash
curl -N http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"langfuse-demo","message":"猫窝可以放洗衣机清洗吗？"}'
```

## 按意图统计 token

启动 Langfuse 并配置项目 Key 后，在 `backend` 目录运行。默认取最近 7 天，按总 token 降序展示。发起和恢复各是一条请求，两条的用量都归到同一个意图。

```bash
python -m scripts.cost_by_intent
python -m scripts.cost_by_intent --days 7 --json > /tmp/douzi-cost-by-intent.json
```

JSON 的 `rows` 含意图、请求数、总 token 和平均 token，后台可读取这份结果。查询达到 1,000 行时，请用 `--days` 缩短统计窗口。
