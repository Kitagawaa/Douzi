import inspect

import pytest
from pydantic import ValidationError

from app.tools.builtin.logistics import query_logistics
from app.tools.builtin.orders import query_order, query_product


def model_properties(tool) -> dict:
    return tool.tool_call_schema.model_json_schema()["properties"]


@pytest.mark.anyio
async def test_query_order_is_async_repeatable_and_shaped() -> None:
    result = await query_order.ainvoke({"order_id": "1001"})

    assert result == await query_order.ainvoke({"order_id": "1001"})
    assert result["order_id"] == "1001"
    assert result["status"] in {"待付款", "已付款", "已发货", "已签收"}
    assert result["amount"] > 0
    assert result["product_name"]
    assert result["created_at"]


@pytest.mark.anyio
async def test_query_product_is_async_repeatable_and_shaped() -> None:
    result = await query_product.ainvoke({"product_name": "猫爬架"})

    assert result == await query_product.ainvoke({"product_name": "猫爬架"})
    assert result["product_name"] == "猫爬架"
    assert result["price"] > 0
    assert result["stock"] >= 0
    assert result["specifications"]


@pytest.mark.anyio
async def test_query_logistics_is_async_repeatable_and_shaped() -> None:
    result = await query_logistics.ainvoke({"order_id": "1001"})

    assert result == await query_logistics.ainvoke({"order_id": "1001"})
    assert result["order_id"] == "1001"
    assert result["status"]
    assert result["current_location"]
    assert result["estimated_delivery"]
    assert len(result["timeline"]) >= 2


def test_tool_schemas_describe_model_visible_arguments() -> None:
    assert all(inspect.iscoroutinefunction(tool.coroutine) for tool in (
        query_order, query_product, query_logistics,
    ))
    assert "订单号" in model_properties(query_order)["order_id"]["description"]
    assert "商品" in model_properties(query_product)["product_name"]["description"]
    assert "物流" in model_properties(query_logistics)["order_id"]["description"]


@pytest.mark.anyio
async def test_blank_input_is_rejected() -> None:
    for tool, key in [
        (query_order, "order_id"),
        (query_product, "product_name"),
        (query_logistics, "order_id"),
    ]:
        with pytest.raises(ValidationError):
            await tool.ainvoke({key: "   "})
