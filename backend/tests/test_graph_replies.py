from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.graph.nodes.chitchat_reply import chitchat_reply
from app.graph.nodes.complaint_reply import complaint_reply
from app.graph.state import initial_turn_state


@pytest.mark.parametrize("reply,route,actions", [
    (complaint_reply, "complaint", [{"type": "transfer_human"}, {"type": "create_ticket",
        "draft": {"ticket_type":"投诉", "description":"本轮问题"}}]),
    (chitchat_reply, "chitchat", []),
])
def test_reply_returns_new_message_and_current_actions_without_mutating_state(reply, route, actions):
    state = initial_turn_state(
        user_id="user-1", conversation_id=1, message="本轮问题",
        history=[HumanMessage("之前的问题"), AIMessage("之前的回复")],
    )
    state["suggested_actions"] = [{"type": "create_ticket"}]
    state["trace"] = [{"node": "classify_intent", "outcome": "投诉" if route == "complaint" else "闲聊"}]
    before = deepcopy(state)

    update = reply(state)

    assert update["route"] == route
    assert update["answer"].strip()
    assert len(update["messages"]) == 1
    assert isinstance(update["messages"][0], AIMessage)
    assert update["messages"][0].content == update["answer"]
    assert update["suggested_actions"] == actions
    assert update["trace"] == [*before["trace"], {"node": reply.__name__, "outcome": "reply"}]
    assert state == before


@pytest.mark.parametrize("reply", [complaint_reply, chitchat_reply])
def test_reply_outputs_do_not_share_mutable_data(reply):
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="你好")
    first, second = reply(state), reply(state)

    first["messages"][0].content = "修改回复"
    first["trace"][0]["outcome"] = "修改记录"
    if first["suggested_actions"]:
        first["suggested_actions"][0]["type"] = "create_ticket"
    else:
        first["suggested_actions"].append({"type": "create_ticket"})

    assert second["messages"][0].content == second["answer"]
    assert second["trace"] == [{"node": reply.__name__, "outcome": "reply"}]
    assert second["suggested_actions"] == (
        [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {
            "ticket_type":"投诉", "description":"你好"}}] if reply is complaint_reply else []
    )
    assert state["trace"] == state["suggested_actions"] == []


def test_other_reply_has_separate_guidance_and_clears_actions():
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="帮我写代码")
    state["intent"] = "其他"
    state["suggested_actions"] = [{"type": "create_ticket"}]
    update = chitchat_reply(state)
    greeting = chitchat_reply({**state, "intent": "闲聊"})
    assert update["answer"] != greeting["answer"]
    assert "具体描述" in update["answer"]
    assert update["messages"][0].content == update["answer"]
    assert update["route"] == "chitchat"
    assert update["suggested_actions"] == []
