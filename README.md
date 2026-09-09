# 豆子客服

基于 React、FastAPI 和 LangChain 的前后端分离 AI 客服项目。

当前已实现：

- SSE 流式客服对话
- PostgreSQL 会话与消息持久化
- 30 分钟内续聊，超时后自动创建新会话
- Token 预算裁剪
- 订单、商品和物流工具调用及完整轨迹持久化
- 售后信息结构化提取
- 单元测试和真实模型评估

## 本地启动

### 1. 启动 PostgreSQL

安装并启动 Docker Desktop，然后在项目根目录运行：

```powershell
docker compose up -d postgres
docker compose ps
```

`postgres` 显示为 `healthy` 后初始化数据库：

```powershell
conda activate douzi
cd backend
pip install -r requirements.txt
Copy-Item .env.example .env
# 在 .env 中填写 CHAT_API_KEY
python -m alembic upgrade head
```

### 2. 启动后端

```powershell
conda activate douzi
cd backend
python main.py
```

后端地址：`http://127.0.0.1:8000`

Swagger 接口文档：`http://127.0.0.1:8000/docs`

主要接口：

- `POST /api/chat`：SSE 流式对话
- `POST /api/extract`：售后信息结构化提取
- `GET /api/health`：健康检查

### 3. 启动前端

另开一个终端：

```powershell
cd frontend
npm install
npm run dev
```

前端地址：`http://localhost:5173`

## 测试

```powershell
conda activate douzi
cd backend
python -m pytest -m "not live" -p no:cacheprovider

cd ..\frontend
node --test tests/*.test.mjs
npm run build
npm run lint
```

普通测试使用 Fake 模型，不会调用真实 LLM。

查看数据库表：

```powershell
docker exec -it douzi-postgres-1 psql -U douzi -d douzi -c "\dt"
```

## 结构化提取评估

先启动后端，再在另一个终端运行：

```powershell
conda activate douzi
cd backend
python evals/evaluate_extract.py
```

评估会调用真实模型，自动比较 `order_id` 和 `request_type`，
`expected_solution` 会输出供人工查看。
