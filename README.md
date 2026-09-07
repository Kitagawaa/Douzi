# 豆子客服

基于 React、FastAPI 和 LangChain 的前后端分离 AI 客服项目。

当前已实现：

- SSE 流式客服对话
- 服务端内存会话历史
- Token 预算裁剪
- 售后信息结构化提取
- 单元测试和真实模型评估

## 本地启动

### 后端

```powershell
conda activate douzi
cd backend
pip install -r requirements.txt
Copy-Item .env.example .env
# 在 .env 中填写 CHAT_API_KEY
python main.py
```

后端地址：`http://127.0.0.1:8000`

Swagger 接口文档：`http://127.0.0.1:8000/docs`

主要接口：

- `POST /api/chat`：SSE 流式对话
- `POST /api/extract`：售后信息结构化提取
- `GET /api/health`：健康检查

### 前端

另开一个终端：

```powershell
cd frontend
npm install
npm run dev
```

前端地址：`http://localhost:5173`

## Docker

安装 Docker 后，可以在项目根目录运行：

```powershell
docker compose up --build
```

容器中的前端地址：`http://localhost:3000`

## 测试

```powershell
cd backend
python -m pytest
```

普通测试使用 Fake 模型，不会调用真实 LLM。

## 结构化提取评估

先启动后端，再在另一个终端运行：

```powershell
conda activate douzi
cd backend
python evals/evaluate_extract.py
```

评估会调用真实模型，自动比较 `order_id` 和 `request_type`，
`expected_solution` 会输出供人工查看。
