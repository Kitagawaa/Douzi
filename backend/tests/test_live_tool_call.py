import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import pytest
import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.common.config import settings
from app.graph.nodes.agent_llm import AGENT_SYSTEM_PROMPT
from app.tools.registry import get_all_specs
from main import app


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_TESTS") != "1",
        reason="设置 RUN_LIVE_TESTS=1 后才调用真实模型",
    ),
]


@pytest.fixture(autouse=True)
def live_mcp_servers(logistics_server_url, aftersales_server_url, monkeypatch):
    from app.common.config import settings

    monkeypatch.setattr(settings, "mcp_logistics_url", logistics_server_url)
    monkeypatch.setattr(settings, "mcp_aftersales_url", aftersales_server_url)


@pytest.mark.anyio
@pytest.mark.parametrize("question,name,args", [
    ("订单 1001 的物流到哪了？", "query_order", {"order_id": "1001"}),
    ("物流单号 SF635299210266 到哪了？", "query_logistics", {"tracking_no": "SF635299210266"}),
    ("请查订单 1001 的金额和下单时间。", "query_order", {"order_id": "1001"}),
    ("猫爬架的价格和库存是多少？", "query_product", {"product_name": "猫爬架"}),
    ("订单1001还在保吗？", "query_warranty", {"order_id": "1001"}),
    ("订单1001的退货处理到哪了？", "query_return_status", {"order_id": "1001"}),
])
async def test_live_model_selects_query_tool(question, name, args) -> None:
    messages = [SystemMessage(AGENT_SYSTEM_PROMPT), HumanMessage(question)]
    specs = await get_all_specs()
    # 每个用例关闭自己的连接，避免 HTTP 连接池跨测试事件循环复用。
    async with httpx.AsyncClient() as client:
        model = ChatOpenAI(
            api_key=settings.chat_api_key, base_url=settings.chat_base_url,
            model=settings.chat_model, http_async_client=client,
        )
        response = await model.bind_tools(
            [spec.tool for spec in specs.values()], parallel_tool_calls=False,
        ).ainvoke(messages)

    assert response.tool_calls, "当前模型未返回标准 tool_calls"
    assert len(response.tool_calls) == 1
    tool_call = response.tool_calls[0]
    assert tool_call["name"] == name
    assert tool_call["args"] == args
    assert tool_call["id"]


@pytest.mark.anyio
async def test_live_model_uses_renamed_mcp_tool_and_parameter(mcp_process, tmp_path, monkeypatch):
    # 只改服务端的工具名和参数名，主项目通过发现结果完成选择和调用。
    source = (Path(__file__).parents[1] / "mcp_servers/logistics_server.py").read_text()
    source = source.replace("async def query_logistics(", "async def lookup_parcel(")
    source = source.replace("tracking_no: Annotated", "parcel_number: Annotated")
    source = source.replace('"tracking_no": tracking_no', '"parcel_number": parcel_number')
    server = tmp_path / "renamed_logistics.py"
    server.write_text(source)
    with mcp_process([sys.executable, str(server)]) as (url, _):
        monkeypatch.setattr(settings, "mcp_logistics_url", url)
        specs = await get_all_specs()
        assert "lookup_parcel" in specs and "query_logistics" not in specs
        async with httpx.AsyncClient() as client:
            model = ChatOpenAI(
                api_key=settings.chat_api_key, base_url=settings.chat_base_url,
                model=settings.chat_model, http_async_client=client,
            )
            response = await model.bind_tools(
                [spec.tool for spec in specs.values()], parallel_tool_calls=False,
            ).ainvoke([
                SystemMessage(AGENT_SYSTEM_PROMPT),
                HumanMessage("物流单号 SF635299210266 到哪了？"),
            ])
        call, = response.tool_calls
        assert call["name"] == "lookup_parcel"
        assert call["args"] == {"parcel_number": "SF635299210266"}
        result = await specs[call["name"]].tool.ainvoke(call)
        assert result.status == "success"
        payload = next(block["text"] for block in result.content if block["type"] == "text")
        assert json.loads(payload)["current_location"] == "上海转运中心"


def check_ticket_followup(client):
    user_id = f"live-ticket-followup-{uuid4()}"
    first = chat_events(client.post("/api/chat", json={
        "user_id": user_id, "conversation_id": None, "message": "帮我创建个工单",
    }))
    cid = first[0]["conversation_id"]
    response = client.post("/api/chat", json={
        "user_id": user_id, "conversation_id": cid, "message": "物流异常，订单号1001",
    })
    assert "event: error" not in response.text
    events = [json.loads(frame.removeprefix("data: ")) for frame in response.text.split("\n\n") if frame]
    answer = "".join(event["text"] for event in events if event["event"] == "delta")
    assert "本次查询已达到处理上限" not in answer
    previews = [event for event in events if event["event"] == "interrupt"]
    if not previews:
        # 泛化描述可能继续追问；补齐具体异常后再核对预览。
        assert events[-1]["event"] == "done"
        response = client.post("/api/chat", json={
            "user_id": user_id, "conversation_id": cid,
            "message": "物流轨迹三天没有更新，需要客服处理，请按这个问题创建工单。",
        })
        assert "event: error" not in response.text
        events = [json.loads(frame.removeprefix("data: ")) for frame in response.text.split("\n\n") if frame]
        previews = [event for event in events if event["event"] == "interrupt"]
    preview, = previews
    assert preview["type"] == "confirm_ticket"
    assert "物流" in preview["ticket"]["description"]
    # 验证到预览即取消，避免这次检查创建实际业务工单。
    chat_events(client.post("/api/chat/resume", json={
        "user_id": user_id, "conversation_id": cid,
        "interrupt_id": preview["interrupt_id"], "confirmed": False,
    }))


def chat_events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for frame in response.text.split("\n\n"):
        if not frame.strip():
            continue
        assert not frame.startswith("event: error"), "真实聊天接口返回 error 事件"
        assert frame.startswith("data: ")
        events.append(json.loads(frame.removeprefix("data: ")))
    assert events[0]["event"] == "conversation"
    assert events[-1] == {"event": "done"}
    return events


def test_live_chat_queries_logistics_and_aftersales_with_followup() -> None:
    # 同一客户端执行完整聊天，模型、数据库和 MCP 都使用真实连接。
    with TestClient(app) as client:
        check_ticket_followup(client)
        for question, names, fragment in [
            ("订单1001的物流到哪了？", ["query_order", "query_logistics"], "上海"),
            ("订单1001还在保吗？", ["query_warranty"], "2027"),
            ("订单1001的退货处理到哪了？", ["query_return_status"], "质检"),
        ]:
            events = chat_events(client.post("/api/chat", json={
                "user_id": f"live-tool-{uuid4()}", "conversation_id": None, "message": question,
            }))
            assert [e["name"] for e in events if e["event"] == "tool"] == names
            answer = "".join(e["text"] for e in events if e["event"] == "delta")
            assert fragment in answer
            assert "模拟" in answer
            assert not any(e["event"] == "interrupt" for e in events)

        for question, name in [
            ("我的商品还在保吗？", "query_warranty"),
            ("退货处理到哪了？", "query_return_status"),
        ]:
            user_id = f"live-followup-{uuid4()}"
            events = chat_events(client.post("/api/chat", json={
                "user_id": user_id, "conversation_id": None, "message": question,
            }))
            assert not any(e["event"] in ("tool", "interrupt") for e in events)
            answer = "".join(e["text"] for e in events if e["event"] == "delta")
            assert "订单号" in answer
            events = chat_events(client.post("/api/chat", json={
                "user_id": user_id, "conversation_id": events[0]["conversation_id"], "message": "订单1001",
            }))
            assert [e["name"] for e in events if e["event"] == "tool"] == [name]

        for question, name in [
            ("订单9999现在是什么状态？", "query_order"),
            ("订单9999还在保吗？", "query_warranty"),
        ]:
            missing = chat_events(client.post("/api/chat", json={
                "user_id": f"live-missing-{uuid4()}", "conversation_id": None, "message": question,
            }))
            assert [e["name"] for e in missing if e["event"] == "tool"] == [name]
            answer = "".join(e["text"] for e in missing if e["event"] == "delta")
            assert "9999" in answer and any(word in answer for word in (
                "未找到", "没有找到", "未查到", "没有查到", "未查询到", "没有查询到",
            ))
            assert "服务暂时不可用" not in answer and "工具执行失败" not in answer

        for confirmed in (True, False):
            user_id = f"live-ticket-{uuid4()}"
            response = client.post("/api/chat", json={
                "user_id": user_id, "conversation_id": None,
                "message": "帮我建个工单，饮水机底部漏水，需要客服处理。",
            })
            assert "event: error" not in response.text
            first = [json.loads(frame.removeprefix("data: ")) for frame in response.text.split("\n\n") if frame]
            pending, = [e for e in first if e["event"] == "interrupt"]
            assert pending["type"] == "confirm_ticket"
            assert "漏水" in pending["ticket"]["description"]
            cid = first[0]["conversation_id"]
            resumed = chat_events(client.post("/api/chat/resume", json={
                "user_id": user_id, "conversation_id": cid,
                "interrupt_id": pending["interrupt_id"], "confirmed": confirmed,
            }))
            answer = "".join(e["text"] for e in resumed if e["event"] == "delta")
            assert "T20" in answer if confirmed else "取消" in answer
            if not confirmed:
                assert "订单号" not in answer and "请补充" not in answer
