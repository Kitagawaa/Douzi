# 豆子客服 MVP 项目架构设计

## 1. 项目目标

第一阶段搭建一个简洁的前后端分离项目骨架，为后续实现 AI 客服做准备。

本阶段只验证三件事：

1. React 前端可以独立运行。
2. FastAPI 后端可以独立运行。
3. 前端可以请求后端健康检查接口。

本阶段不接入 LLM，不实现聊天、会话历史或结构化提取。

## 2. 技术选择

### 前端

- React
- TypeScript
- Vite
- npm

### 后端

- Python 3.12
- FastAPI
- Uvicorn
- pytest
- `requirements.txt` 管理 Python 依赖

### 部署

- Docker
- Docker Compose

Docker 只是后续服务器部署方式，不是本地开发的前置条件。

## 3. 仓库结构

项目采用单一 Git 仓库，前端和后端是两个独立工程：

```text
Douzi/
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   └── styles.css
│   ├── Dockerfile
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── tsconfig.json
│   └── vite.config.ts
│
├── backend/
│   ├── tests/
│   │   └── test_health.py
│   ├── .env.example
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
│
├── .gitignore
├── compose.yaml
└── README.md
```

初始化阶段不创建空的 `api/`、`core/`、`services/` 或 `schemas/` 目录。实现聊天功能时，再根据实际职责增加模块。

## 4. 本地开发方式

本地开发不依赖 Docker。

### 启动后端

```powershell
cd backend
pip install -r requirements.txt
python main.py
```

后端监听：

```text
http://127.0.0.1:8000
```

### 启动前端

```powershell
cd frontend
npm install
npm run dev
```

前端监听：

```text
http://localhost:5173
```

Vite 把浏览器发往 `/api` 的请求代理到 `http://127.0.0.1:8000`。

## 5. 初始化阶段的数据流

前端启动后请求：

```text
GET /api/health
```

Vite 在本地开发环境中移除 `/api` 前缀，并转发为：

```text
GET http://127.0.0.1:8000/health
```

后端返回：

```json
{"status": "ok"}
```

前端根据请求结果显示“后端服务正常”或“无法连接后端服务”。

## 6. 后端入口

`backend/main.py` 是可直接执行的应用入口，只负责：

- 创建 FastAPI 应用。
- 注册 `GET /health`。
- 通过 `python main.py` 启动 Uvicorn。

初始化阶段不引入配置对象、生命周期函数、依赖注入或业务分层。

## 7. Docker 方式

Docker 配置用于后续服务器部署和容器化验证，不替代本地直接启动方式。

第一阶段保持简单：

- `backend` 容器运行 Uvicorn。
- `frontend` 容器运行 Vite 服务。
- 两个容器通过 Compose 内部网络通信。
- 宿主机通过 `http://localhost:3000` 访问前端。
- 容器内的 Vite 把 `/api` 代理到 `http://backend:8000`。

真正上线服务器时，再把前端镜像升级为 Node 构建、Nginx 托管静态文件的生产方案。本阶段不提前引入 Nginx、HTTPS、数据库和反向代理配置。

## 8. 环境变量

- 后端真实环境变量放在 `backend/.env`，不提交 Git。
- `backend/.env.example` 只列出变量名称和示例，不保存真实密钥。
- 前端不得保存 LLM API Key。
- 初始化阶段尚未调用 LLM，因此 `.env.example` 暂不添加模型配置；实现聊天功能时按实际需求添加。

## 9. 后续聊天功能边界

下一阶段实现聊天功能时遵循以下方向：

- 参考 LangChain 官方的简洁用法调用聊天模型。
- 会话历史暂时保存在后端进程内存中。
- 服务重启后允许历史记录丢失。
- 前端只通过 HTTP/SSE 接口访问模型，绝不直接持有模型密钥。
- 只在真实需求出现时增加代码分层。

本节只确定方向，不属于本次项目初始化的实现范围。

## 10. 验收标准

项目初始化完成时必须满足：

1. 在没有 Docker 的情况下，可以通过 `python main.py` 启动后端。
2. 可以通过 `npm run dev` 启动前端。
3. 前端页面显示项目名称和后端连接状态。
4. 后端 `/health` 接口有自动化测试。
5. 前端能够通过 Vite 代理访问后端，不需要在 FastAPI 中配置 CORS。
6. `docker compose up --build` 可以同时启动前后端。
7. 项目中没有 LLM、聊天、数据库及不必要的预留分层代码。
8. 初始化过程不执行 Git 提交，提交时机由用户决定。
