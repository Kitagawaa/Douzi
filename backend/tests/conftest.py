import json

import httpx
import pytest
from langchain_openai import ChatOpenAI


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
async def graph_model(graph_responses):
    # 只替换 HTTP 边界，保留模型适配器、工具 schema、解析与 usage 行为。
    async def handle(request):
        graph_responses["requests"].append(json.loads(request.content))
        if "pause" in graph_responses:
            graph_responses["started"].set()
            await graph_responses["pause"].wait()
        if graph_responses["error"] is not None:
            raise graph_responses["error"]
        if graph_responses["status"] != 200:
            return httpx.Response(graph_responses["status"], json={"error": {"message": "service error"}})
        item = dict(graph_responses["items"].pop(0))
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
