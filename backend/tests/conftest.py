import json
from contextlib import contextmanager
import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx
import pytest
from langchain_openai import ChatOpenAI


@pytest.fixture(autouse=True)
def audit_storage(monkeypatch, request):
    """普通用例隔离审计数据库；审计集成和真实服务用例保留实际写入。"""
    if request.node.get_closest_marker("audit_db") or request.node.get_closest_marker("live"):
        return
    from unittest.mock import AsyncMock
    from app.db import tool_audit_repository
    monkeypatch.setattr(tool_audit_repository, "add_call", AsyncMock())


class GraphResponseStream(httpx.AsyncByteStream):
    def __init__(self, frames, control):
        self.frames = frames
        self.control = control

    async def __aiter__(self):
        for index, frame in enumerate(self.frames):
            yield frame
            if index == 0:
                if self.control.get("eof"):
                    return
                if self.control.get("started"):
                    self.control["started"].set()
                if self.control.get("pause"):
                    await self.control["pause"].wait()
                if self.control.get("error"):
                    raise self.control["error"]

    async def aclose(self):
        if self.control.get("closed"):
            self.control["closed"].set()


@pytest.fixture
def graph_responses():
    return {"items": [], "requests": [], "status": 200, "error": None}


@pytest.fixture
async def graph_model(graph_responses, mcp_discovery):
    # 只替换 HTTP 边界，保留模型适配器、工具 schema、解析与 usage 行为。
    async def handle(request):
        payload = json.loads(request.content)
        graph_responses["requests"].append(payload)
        if "pause" in graph_responses:
            graph_responses["started"].set()
            await graph_responses["pause"].wait()
        if graph_responses["error"] is not None:
            raise graph_responses["error"]
        if graph_responses["status"] != 200:
            return httpx.Response(graph_responses["status"], json={"error": {"message": "service error"}})
        item = dict(graph_responses["items"].pop(0))
        if payload.get("response_format", {}).get("json_schema", {}).get("name") == "IntentClassification":
            try:
                classification = json.loads(item.get("content") or "")
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(classification, dict) and "intent" in classification:
                    classification.setdefault("order_query", "direct")
                    item["content"] = json.dumps(classification, ensure_ascii=False)
        reason = item.pop("finish_reason", "tool_calls" if item.get("tool_calls") else "stop")
        usage = item.pop("usage", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        chunks = item.pop("chunks", None)
        control = item.pop("control", {})
        repeat_usage = item.pop("repeat_usage", False)
        same_chunk = item.pop("same_chunk", False)
        if graph_responses["requests"][-1].get("stream"):
            completion_id = f"completion-{len(graph_responses['requests'])}"
            base = {"id": completion_id, "object": "chat.completion.chunk", "created": 0, "model": "test-model"}
            deltas = []
            content = item.get("content") or ""
            for part in chunks if chunks is not None else ([content] if content else []):
                deltas.append({"content": part})
            if item.get("tool_calls"):
                tool_delta = {"tool_calls": [{"index": i, **call} for i, call in enumerate(item["tool_calls"])]}
                if same_chunk and deltas:
                    deltas[0].update(tool_delta)
                else:
                    deltas.append(tool_delta)
            if not deltas:
                deltas = [{"content": ""}]
            deltas[0] = {"role": "assistant", **deltas[0], "reasoning_content": "PRIVATE_REASONING"}
            payloads = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas]
            payloads.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
            if repeat_usage:
                for payload in payloads:
                    payload["usage"] = usage
            if usage is not None:
                payloads.append({**base, "choices": [], "usage": usage})
            frames = [f"data: {json.dumps(p, ensure_ascii=False)}\n\n".encode() for p in payloads]
            frames.append(b"data: [DONE]\n\n")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=GraphResponseStream(frames, control))
        return httpx.Response(200, json={
            "id": f"completion-{len(graph_responses['requests'])}", "object": "chat.completion",
            "created": 0, "model": "test-model", "usage": usage,
            "choices": [{"index": 0, "finish_reason": reason, "message": {"role": "assistant", **item}}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        yield ChatOpenAI(
            api_key="test-key", base_url="https://model.test/v1", model="test-model",
            http_async_client=client, max_retries=0, stream_usage=True,
        )


@pytest.fixture(scope="session")
def mcp_process(tmp_path_factory):
    """为集成用例启动独立服务，允许指定同一端口验证重启。"""
    @contextmanager
    def start(command=None, port=None, server="logistics"):
        if port is None:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
        backend = Path(__file__).resolve().parents[1]
        log_path = tmp_path_factory.mktemp("mcp") / "server.log"
        with log_path.open("w") as output:
            process = subprocess.Popen(
                command or [sys.executable, "-m", f"mcp_servers.{server}_server"],
                cwd=backend,
                env={**os.environ, f"MCP_{server.upper()}_PORT": str(port), "PYTHONPATH": str(backend)},
                stdout=output, stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 10
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        pytest.fail(f"MCP 测试进程启动失败：{log_path.read_text()}")
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                            break
                    except OSError:
                        time.sleep(0.05)
                yield f"http://127.0.0.1:{port}/mcp", process
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)
    return start


@pytest.fixture(scope="session")
def logistics_server_url(mcp_process):
    with mcp_process() as (url, _):
        yield url


@pytest.fixture(scope="session")
def aftersales_server_url(mcp_process):
    with mcp_process(server="aftersales") as (url, _):
        yield url


@pytest.fixture(scope="session")
def logistics_spec(logistics_server_url):
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from app.tools.registry import ToolSpec

    tools = asyncio.run(MultiServerMCPClient({
        "logistics": {"transport": "http", "url": logistics_server_url},
    }).get_tools())
    tool = next(tool for tool in tools if tool.name == "query_logistics")
    return ToolSpec(
        name=tool.name, description=tool.description, json_schema=tool.tool_call_schema,
        tool=tool, label="查询物流", source="mcp", mcp_server="logistics",
    )


@pytest.fixture
def mcp_discovery(monkeypatch, logistics_spec):
    """发现阶段返回测试服务的工具，调用阶段仍通过真实 HTTP 执行。"""
    from unittest.mock import AsyncMock
    from app.tools import mcp_client

    monkeypatch.setattr(mcp_client, "fetch_mcp_tools", AsyncMock(return_value={"logistics": [logistics_spec.tool]}))


@pytest.fixture
def tool_specs(mcp_discovery, logistics_spec):
    from app.tools import registry

    return {**registry._registry, logistics_spec.name: logistics_spec}
