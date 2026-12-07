# 豆子客服 · Douzi

豆子客服是一个面向电商售前咨询和售后服务的 AI 客服项目。用户可以用自然语言询问商品和政策、跟进订单与物流，或提交售后工单。项目使用模拟业务数据演示完整流程。

前端使用 React 和 TypeScript，后端使用 FastAPI 和 LangGraph，通过 SSE 流式返回回复和交互事件。LangGraph 根据意图把请求发给知识检索、业务 Agent 或固定处理流程。PostgreSQL 保存会话、知识原文和工单，Milvus 提供混合检索。

![豆子客服系统架构图](docs/assets/douzi-architecture.png)

[架构说明、功能设计与评测](docs/README.md)

## 核心功能

- **知识问答**　用 Milvus 做向量与 BM25 混合召回，再调用精排模型筛选证据。回答附带可点击的来源编号，证据不足的问题会被记录，供后续审核和补充知识。
- **订单与售后**　Agent 调用内置工具查询模拟订单，并通过 MCP 查询物流、保修和退货进度。需要选单或确认工单时，流程暂停，收到用户操作后继续。
- **多轮对话**　保存会话和工具调用轨迹，支持切换历史会话、承接上一轮的订单或商品，以及对较早的消息做摘要以控制上下文长度。
- **知识运营**　支持导入 Markdown、管理知识来源、从历史会话抽取问答并审核入库。知识库后台可查看评测趋势，配置 Langfuse 后可查看链路追踪。

## 本地启动

准备 Python 3.12、Node.js 24 和 Docker Compose。以下命令以 macOS 或 Linux 的终端为例，后端和前端在宿主机运行，数据库和向量检索服务由 Docker 启动。

### 1. 安装后端依赖并配置模型

首次配置时，从仓库根目录执行以下命令。

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

在 `backend/.env` 填写 `CHAT_API_KEY`。默认使用硅基流动，同一个 Key 用于聊天、Embedding 和精排。其他配置见 [环境变量模板](backend/.env.example)。

### 2. 启动数据库并导入样例知识

在同一终端继续执行，保持 Python 虚拟环境已激活。

```bash
cd ..
docker compose up -d --wait postgres milvus-standalone
cd backend
python -m alembic upgrade head
python -m scripts.build_kb
python -m scripts.vectorize_kb
python main.py
```

`build_kb` 会把 [样例知识](backend/data/kb) 切分后写入 PostgreSQL，`vectorize_kb` 会调用 Embedding 接口并写入 Milvus。后端启动后可访问 [Swagger 接口文档](http://127.0.0.1:8000/docs)。

### 3. 启动前端

另开一个终端，从仓库根目录启动前端。

```bash
cd frontend
npm ci
npm run dev
```

打开 [豆子客服页面](http://localhost:5173)。

### 4. 启用物流和售后查询

如果要体验物流、保修或退货进度查询，在两个终端分别进入 `backend/`、激活同一个虚拟环境，启动对应的 MCP 服务。

| 服务 | 启动命令 | 默认端口 |
| --- | --- | --- |
| 物流 | `python -m mcp_servers.logistics_server` | `8101` |
| 售后 | `python -m mcp_servers.aftersales_server` | `8102` |

## 演示

| 场景 | 可以这样问 | 观察点 |
| --- | --- | --- |
| 知识问答 | “买多少可以包邮？” | 打开回答里的来源编号，查看引用的配送规则。 |
| 多轮物流查询 | 先问“查一下订单 1001”，再问“它到哪了？” | 观察 Agent 如何沿用上一轮的订单信息并调用物流工具。 |
| 售后选单 | “我想申请退款” | 按页面提示选择模拟订单，观察客服如何带着订单信息继续处理。 |

## 测试

启动本地 PostgreSQL 后，激活 Python 虚拟环境，从仓库根目录运行后端测试。`not live` 会排除调用真实外部服务的用例。

```bash
python -m pytest -m "not live"
```

在 `frontend/` 安装依赖后，可以运行测试、构建和静态检查。

```bash
node --test tests/*.test.mjs
npm run build
npm run lint
```
