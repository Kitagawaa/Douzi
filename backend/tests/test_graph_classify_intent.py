import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from openai import APIConnectionError, APITimeoutError, AuthenticationError, BadRequestError
from pydantic import ValidationError

from app.graph.nodes.classify_intent import classify_intent
from app.graph.nodes.chitchat_reply import chitchat_reply
from app.graph.nodes.complaint_reply import complaint_reply
from app.graph.routing import route_by_intent
from app.graph.state import initial_turn_state


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def response():
    return {"content": '{"intent":"物流","confidence":0.95,"order_query":"direct"}', "status": 200, "error": None, "requests": []}


@pytest.fixture
async def model(response):
    async def handle(request):
        response["requests"].append(json.loads(request.content))
        if "pause" in response:
            response["started"].set()
            await response["pause"].wait()
        if response["error"] is not None:
            raise response["error"]
        if response["status"] != 200:
            return httpx.Response(response["status"], json={"error": {"message": "service error"}})
        return httpx.Response(200, json={
            "id": "completion-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": response["content"],
            }}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        yield ChatOpenAI(
            api_key="test-key", base_url="https://model.test/v1", model="test-model",
            http_async_client=client, max_retries=0,
        )


def question_state(message="它到哪了？", history=()):
    state = initial_turn_state(user_id="user-1", conversation_id=1, message=message, history=history)
    # 分类测试直接准备上游输出，coref 的模型行为由专用测试覆盖。
    state["resolved_query"] = message
    state["trace"] = [{"node": "coref", "outcome": "passthrough"}]
    return state


@pytest.mark.anyio
@pytest.mark.parametrize("intent,expected_route", [
    ("商品咨询", "knowledge"), ("退款退货", "refund_flow"), ("物流", "business"),
    ("订单", "business"), ("售后", "refund_flow"), ("投诉", "complaint"), ("人工", "complaint"), ("闲聊", "chitchat"), ("其他", "chitchat"),
])
async def test_structured_intents_feed_existing_routing(model, response, intent, expected_route):
    response["content"] = json.dumps({"intent": intent, "confidence": .95, "order_query": "direct"}, ensure_ascii=False)
    state = question_state()
    before = deepcopy(state)

    update = await classify_intent(state, model=model)

    assert update == {
        "intent": intent,
        "intent_confidence": .95,
        "ticket_requested": False,
        "order_query": "direct",
        "trace": [
            {"node": "coref", "outcome": "passthrough"},
            {"node": "classify_intent", "outcome": intent},
        ],
    }
    assert state == before
    state.update(update)
    assert route_by_intent(state) == expected_route
    assert len(response["requests"]) == 1
    assert response["requests"][0]["response_format"]["type"] == "json_schema"


@pytest.mark.anyio
async def test_classifier_sends_recent_text_history_and_current_question_once(model, response):
    history = [HumanMessage(f"问题{i}") if i % 2 == 0 else AIMessage(f"回复{i}") for i in range(8)]
    history.extend([
        SystemMessage("旧系统内容"),
        AIMessage("工具申请", tool_calls=[{"name": "query_order", "args": {}, "id": "tool-1", "type": "tool_call"}]),
        ToolMessage("工具结果", tool_call_id="tool-1"),
        HumanMessage(" \n"),
        HumanMessage(content=[{"type": "text", "text": "非纯文本"}]),
    ])
    state = question_state(message="  本轮问题\n", history=history)

    await classify_intent(state, model=model)

    request = response["requests"][0]
    assert [m["content"] for m in request["messages"][1:]] == [
        "问题2", "回复3", "问题4", "回复5", "问题6", "回复7", "  本轮问题\n",
    ]
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][-1]["role"] == "user"
    assert "tools" not in request


@pytest.mark.anyio
async def test_classifier_excludes_invalid_tool_requests_from_history(model, response):
    state = question_state(history=[
        HumanMessage("查订单1001"),
        AIMessage("尝试查订单", invalid_tool_calls=[{
            "name": "query_order", "args": "{bad json", "id": "tool-1",
            "error": "invalid JSON", "type": "invalid_tool_call",
        }]),
    ])

    await classify_intent(state, model=model)

    assert response["requests"][0]["messages"][1:] == [
        {"role": "user", "content": "查订单1001"},
        {"role": "user", "content": "它到哪了？"},
    ]


@pytest.mark.anyio
async def test_classifier_limits_history_without_truncating_current_question(model, response):
    question = "完整的当前问题" * 1000
    state = question_state(message=question, history=[HumanMessage("旧内容" * 10000)])

    await classify_intent(state, model=model)

    assert [m["content"] for m in response["requests"][0]["messages"][1:]] == [question]
    assert state["messages"][0].content == "旧内容" * 10000


@pytest.mark.anyio
@pytest.mark.parametrize("content,error", [
    ("这不是JSON", ValidationError), ("{}", ValidationError),
    ('{"intent":"未知类别","confidence":0.95}', ValidationError),
    ('{"intent":"物流"}', ValidationError),
    ('{"intent":"物流","confidence":0.95,"ticket_requested":false}', ValidationError),
    ('{"intent":"物流","answer":"不应回答","confidence":0.95}', ValidationError),
    (None, ValueError),
])
async def test_invalid_structured_output_propagates_without_state_update(model, response, content, error):
    response["content"] = content
    state = question_state()
    state["intent"], state["route"] = "订单", "business"
    before = deepcopy(state)

    with pytest.raises(error):
        await classify_intent(state, model=model)

    assert state == before
    assert len(response["requests"]) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("status,error", [(401, AuthenticationError), (400, BadRequestError)])
async def test_upstream_errors_propagate_without_fallback(model, response, status, error):
    response["status"] = status
    state = question_state()
    before = deepcopy(state)

    with pytest.raises(error):
        await classify_intent(state, model=model)

    assert state == before
    assert len(response["requests"]) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("failure,error", [
    (httpx.ConnectError("unavailable"), APIConnectionError),
    (httpx.ReadTimeout("timeout"), APITimeoutError),
])
async def test_connection_and_timeout_propagate(model, response, failure, error):
    response["error"] = failure

    with pytest.raises(error):
        await classify_intent(question_state(), model=model)


@pytest.mark.anyio
async def test_task_cancellation_propagates(model, response):
    response["pause"], response["started"] = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(classify_intent(question_state(), model=model))
    await asyncio.wait_for(response["started"].wait(), timeout=2)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.anyio
async def test_classifier_rejects_unprepared_question_before_model_call(model, response):
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="原始问题")

    with pytest.raises(ValueError):
        await classify_intent(state, model=model)

    assert response["requests"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("confidence", [0, .45, 1])
async def test_other_intent_preserves_model_confidence(model, response, confidence):
    response["content"] = json.dumps({"intent": "其他", "confidence": confidence, "order_query": "direct"})
    state = question_state("帮我写个排序程序")
    update = await classify_intent(state, model=model)
    assert update["intent"] == "其他"
    assert update["intent_confidence"] == confidence
    assert route_by_intent(update) == "chitchat"
    assert state["intent"] is None


@pytest.mark.anyio
@pytest.mark.parametrize("confidence", [-.1, 1.1, "0.9", True, None])
async def test_invalid_confidence_propagates_without_state_update(model, response, confidence):
    response["content"] = json.dumps({"intent": "订单", "confidence": confidence, "order_query": "direct"})
    state = question_state()
    before = deepcopy(state)
    with pytest.raises(ValidationError):
        await classify_intent(state, model=model)
    assert state == before


@pytest.mark.anyio
@pytest.mark.parametrize("question,intent,expected_route,expected_actions", [
    ("我要投诉", "投诉", "complaint", [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {"ticket_type":"投诉", "description":"我要投诉"}}]),
    ("帮我转人工", "人工", "complaint", [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {"ticket_type":"咨询", "description":"帮我转人工"}}]),
    ("你好", "闲聊", "chitchat", []),
])
async def test_classification_routes_to_fixed_reply_with_history_preserved(
    model, response, question, intent, expected_route, expected_actions,
):
    response["content"] = json.dumps({"intent": intent, "confidence": .95, "order_query": "direct"}, ensure_ascii=False)
    state = question_state(message=question, history=[HumanMessage("查订单"), AIMessage("请提供订单号")])
    state.update(await classify_intent(state, model=model))

    route = route_by_intent(state)
    reply = {"complaint": complaint_reply, "chitchat": chitchat_reply}[route]
    update = reply(state)
    # 手动串联时显式合并消息；正式组图后由 State 的 reducer 完成。
    state["messages"] = add_messages(state["messages"], update.pop("messages"))
    state.update(update)

    assert state["route"] == expected_route
    assert state["suggested_actions"] == expected_actions
    assert [m.content for m in state["messages"]] == ["查订单", "请提供订单号", question, state["answer"]]
    assert [entry["node"] for entry in state["trace"]] == ["coref", "classify_intent", f"{expected_route}_reply"]
    assert len(response["requests"]) == 1
