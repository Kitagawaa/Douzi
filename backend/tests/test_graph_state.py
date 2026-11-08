import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from app.graph.state import ConversationState, initial_turn_state
from app.knowledge_base.retrieval import RetrievalResult


def test_initial_turn_state_preserves_history_and_current_question() -> None:
    history = [HumanMessage("查订单1001", id="question-1"), AIMessage("已发货", id="answer-1")]

    state = initial_turn_state(
        user_id="user-1", conversation_id=1, message="  它到哪了？\n", history=history,
    )

    assert state["user_id"] == "user-1"
    assert state["conversation_id"] == 1
    assert [message.content for message in state["messages"]] == ["查订单1001", "已发货", "  它到哪了？\n"]
    assert [message.id for message in state["messages"][:2]] == ["question-1", "answer-1"]
    assert isinstance(state["messages"][-1], HumanMessage)
    state["messages"][0].content = "修改副本"
    assert history[0].content == "查订单1001"
    assert len(history) == 2


def test_initial_turn_state_resets_previous_outputs() -> None:
    previous = initial_turn_state(user_id="user-1", conversation_id=1, message="我要投诉")
    previous.update(
        intent="投诉", intent_confidence=.9, route="complaint", answer="上一轮回答", resolved_query="我要投诉",
        suggested_actions=[{"type": "create_ticket"}],
        retrieval_result=RetrievalResult([], "no_hit", None, .3, []),
        evidence_sufficient=False, order_id="MOCK1", order_data={"order_id":"MOCK1"},
        agent_steps=6, tokens_used=12000, token_usage_estimated=True,
        agent_stop_reason="context_limit", citations=[{"n": 1, "chunk_id": 7}],
        trace=[{"node": "complaint_reply", "outcome": "reply"}],
    )

    state = initial_turn_state(
        user_id="user-1", conversation_id=1, message="查物流", history=previous["messages"],
    )

    assert state["resolved_query"] == state["answer"] == ""
    assert state["intent"] is state["route"] is None
    assert state["intent_confidence"] is None
    assert state["order_id"] is state["order_data"] is None
    assert state["retrieval_result"] is state["evidence_sufficient"] is None
    assert state["agent_steps"] == state["tokens_used"] == 0
    assert state["token_usage_estimated"] is False
    assert state["agent_stop_reason"] is None
    assert state["citations"] == []
    assert state["suggested_actions"] == state["trace"] == []
    assert [message.content for message in state["messages"]] == ["我要投诉", "查物流"]
    state["suggested_actions"].append({"type": "transfer_human"})
    state["trace"].append({"node": "coref", "outcome": "passthrough"})
    assert previous["suggested_actions"] == [{"type": "create_ticket"}]
    assert previous["trace"] == [{"node": "complaint_reply", "outcome": "reply"}]


@pytest.mark.parametrize("field,value", [
    ("user_id", ""), ("user_id", " \t"), ("message", ""), ("message", " \n"),
    ("conversation_id", 0), ("conversation_id", -1), ("conversation_id", True),
    ("conversation_id", 1.5), ("conversation_id", "1"),
])
def test_initial_turn_state_rejects_invalid_input(field: str, value: object) -> None:
    arguments = {"user_id": "user-1", "conversation_id": None, "message": "你好"}
    arguments[field] = value
    with pytest.raises(ValueError):
        initial_turn_state(**arguments)


def test_state_message_updates_keep_history_and_replace_matching_ids() -> None:
    history = [HumanMessage("之前的问题", id="question-1"), AIMessage("旧回答", id="answer-1")]
    state = initial_turn_state(user_id="user-1", conversation_id=None, message="继续", history=history)
    builder = StateGraph(ConversationState)
    builder.add_node("reply", lambda _: {"messages": [
        AIMessage("更正的回答", id="answer-1"), AIMessage("本轮回答", id="answer-2"),
    ]})
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)

    result = builder.compile().invoke(state)

    assert [message.content for message in result["messages"]] == ["之前的问题", "更正的回答", "继续", "本轮回答"]
    assert [message.content for message in history] == ["之前的问题", "旧回答"]
    assert history[0].id == "question-1"
