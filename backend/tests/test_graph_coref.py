from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.graph.nodes.coref import coref
from app.graph.state import initial_turn_state


def test_coref_preserves_current_question_without_changing_messages() -> None:
    state = initial_turn_state(
        user_id="user-1", conversation_id=1, message="  它到哪了？\n",
        history=[HumanMessage("订单1001"), AIMessage("订单已发货")],
    )
    state["trace"] = [{"node": "previous", "outcome": "ok"}]
    before = deepcopy(state)

    update = coref(state)

    assert update == {
        "resolved_query": "  它到哪了？\n",
        "trace": [
            {"node": "previous", "outcome": "ok"},
            {"node": "coref", "outcome": "passthrough"},
        ],
    }
    assert state == before


@pytest.mark.parametrize("messages", [
    [], [AIMessage("旧回答")], [HumanMessage(" \n")],
    [HumanMessage(content=[{"type": "text", "text": "列表内容"}])],
    [HumanMessage("旧问题"), AIMessage("旧回答")],
])
def test_coref_rejects_missing_or_invalid_current_question(messages: list) -> None:
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="当前问题")
    state["messages"] = messages

    with pytest.raises(ValueError):
        coref(state)
