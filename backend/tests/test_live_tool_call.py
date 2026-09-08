import json
import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from app.api.chat import store
from app.core.llm import get_chat_model
from app.core.prompts import CUSTOMER_SERVICE_PROMPT
from app.tools.registry import get_all_tools
from main import app


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_TESTS") != "1",
        reason="设置 RUN_LIVE_TESTS=1 后才调用真实模型",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("question,name,args", [
    ("订单 1001 的物流到哪了？", "query_logistics", {"order_id": "1001"}),
    ("请查订单 1001 的金额和下单时间。", "query_order", {"order_id": "1001"}),
    ("猫爬架的价格、库存和规格是什么？", "query_product", {"product_name": "猫爬架"}),
])
async def test_live_model_selects_query_tool(question, name, args) -> None:
    messages = CUSTOMER_SERVICE_PROMPT.format_messages(
        history=[HumanMessage(question)],
    )
    response = await get_chat_model().bind_tools(
        get_all_tools(), parallel_tool_calls=False,
    ).ainvoke(messages)

    assert response.tool_calls, "当前模型未返回标准 tool_calls"
    assert len(response.tool_calls) == 1
    tool_call = response.tool_calls[0]
    assert tool_call["name"] == name
    assert tool_call["args"] == args
    assert tool_call["id"]


def test_live_chat_returns_tool_and_streamed_logistics_answer() -> None:
    session_id = f"live-tool-{uuid4()}"
    try:
        with TestClient(app) as client:
            response = client.post("/api/chat", json={
                "session_id": session_id,
                "message": "订单 1001 的物流到哪了？",
            })

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = []
        for frame in response.text.split("\n\n"):
            if not frame.strip():
                continue
            assert not frame.startswith("event: error"), "真实聊天接口返回 error 事件"
            assert frame.startswith("data: ")
            events.append(json.loads(frame.removeprefix("data: ")))

        assert events[0] == {
            "event": "tool", "name": "query_logistics", "label": "查询物流",
        }
        assert events[-1] == {"event": "done"}
        deltas = events[1:-1]
        assert deltas
        assert all(event["event"] == "delta" for event in deltas)
        answer = "".join(event["text"] for event in deltas)
        assert "1001" in answer or "上海转运中心" in answer
        history = store.get(session_id)
        assert len(history) == 2
        assert history[-1].content == answer
    finally:
        store.clear(session_id)
