# 豆子客服

前后端分离的 AI 客服项目。当前只包含 React、FastAPI 和 Docker 基础骨架。

## 本地启动

### 后端

```powershell
conda activate douzi
cd backend
pip install -r requirements.txt
python main.py
```

后端地址：`http://127.0.0.1:8000`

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
