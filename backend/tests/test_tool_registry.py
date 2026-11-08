import pytest

from app.tools.builtin.orders import query_order
from app.tools.registry import get_all_tools, get_tool_spec, register


def test_registry_exposes_tools_in_stable_order() -> None:
    expected_names = ["query_order", "query_product", "query_faq", "show_ticket_form", "create_ticket", "transfer_human"]

    assert [tool.name for tool in get_all_tools()] == expected_names


def test_registry_keeps_model_schema_and_execution_policy_together() -> None:
    spec = get_tool_spec("query_order")

    assert spec is not None
    assert spec.name == query_order.name
    assert spec.description == query_order.description
    assert spec.json_schema == query_order.tool_call_schema.model_json_schema()
    assert spec.label == "查询订单"
    assert spec.permission == "read"
    assert spec.timeout == 5.0
    assert spec.max_retries == 1


def test_registry_returns_none_for_unknown_tool() -> None:
    assert get_tool_spec("missing_tool") is None


def test_registry_rejects_duplicate_tool_names() -> None:
    with pytest.raises(ValueError, match="query_order"):
        register(query_order, "重复注册")
