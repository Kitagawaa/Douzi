import json
import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from main import app


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_TESTS") != "1",
        reason="设置 RUN_LIVE_TESTS=1 后才调用真实模型",
    ),
]


def read_sse_text(response_text: str) -> str:
    """从 SSE 响应中拼接模型返回的文本。"""
    parts: list[str] = []

    for frame in response_text.split("\n\n"):
        if frame.startswith("event: error"):
            pytest.fail(frame)
        if not frame.startswith("data: "):
            continue

        data = frame.removeprefix("data: ")
        event = json.loads(data)
        if event["event"] == "delta":
            parts.append(event["text"])

    return "".join(parts)


def read_conversation_id(response_text: str) -> int:
    for frame in response_text.split("\n\n"):
        if frame.startswith("data: "):
            event = json.loads(frame.removeprefix("data: "))
            if event["event"] == "conversation":
                return event["conversation_id"]
    raise AssertionError("响应中缺少 conversation 事件")


def test_live_chat_streams_and_remembers_history() -> None:
    user_id = str(uuid4())
    memory_code = f"DOUZI-{uuid4().hex[:8]}"

    with TestClient(app) as client:
        first_response = client.post(
            "/api/chat",
            json={
                "user_id": user_id,
                "conversation_id": None,
                "message": f"请记住验证码 {memory_code}，只回复收到。",
            },
        )
        conversation_id = read_conversation_id(first_response.text)
        second_response = client.post(
            "/api/chat",
            json={
                "user_id": user_id,
                "conversation_id": conversation_id,
                "message": "我刚才的验证码是什么？只回复验证码。",
            },
        )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert 'data: {"event": "done"}' in first_response.text
    assert 'data: {"event": "done"}' in second_response.text
    assert memory_code in read_sse_text(second_response.text)
