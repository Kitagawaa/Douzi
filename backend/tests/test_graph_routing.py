from copy import deepcopy
from typing import get_args

import pytest

from app.graph.routing import INTENT_TO_ROUTE, route_by_intent
from app.graph.state import Intent, initial_turn_state


@pytest.mark.parametrize("intent,expected", [
    ("商品咨询", "knowledge"), ("退款退货", "refund_flow"),
    ("订单", "business"), ("物流", "business"), ("售后", "refund_flow"),
    ("投诉", "complaint"), ("人工", "complaint"), ("闲聊", "chitchat"), ("其他", "chitchat"),
])
def test_all_intents_route_to_expected_exit(intent: str, expected: str) -> None:
    state = initial_turn_state(user_id="user-1", conversation_id=1, message="测试问题")
    state["intent"] = intent
    before = deepcopy(state)

    assert route_by_intent(state) == expected
    assert state == before


def test_routing_covers_exactly_the_supported_intents() -> None:
    assert set(INTENT_TO_ROUTE) == set(get_args(Intent))


def test_routing_only_requires_the_classified_intent() -> None:
    assert route_by_intent({"intent": "订单"}) == "business"


@pytest.mark.parametrize("classification", [
    {},
    {"intent": None},
    {"intent": "未知类别"},
    {"intent": ""},
])
def test_inconsistent_classification_state_raises(classification: dict) -> None:
    with pytest.raises(ValueError):
        route_by_intent(classification)
