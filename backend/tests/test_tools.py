import inspect

import pytest
from pydantic import ValidationError

from langchain_core.tools import tool
from mcp_servers.logistics_server import query_logistics as logistics_query
from app.tools.builtin.orders import query_order, query_product


query_logistics = tool(logistics_query)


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
    assert result["tracking_no"].startswith("SF")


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
    result = await query_logistics.ainvoke({"tracking_no": "SF123456789012"})

    assert result == await query_logistics.ainvoke({"tracking_no": "SF123456789012"})
    assert result["tracking_no"] == "SF123456789012"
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
    assert "物流单号" in model_properties(query_logistics)["tracking_no"]["description"]


@pytest.mark.anyio
async def test_blank_input_is_rejected() -> None:
    for tool, key in [
        (query_order, "order_id"),
        (query_product, "product_name"),
        (query_logistics, "tracking_no"),
    ]:
        with pytest.raises(ValidationError):
            await tool.ainvoke({key: "   "})


@pytest.mark.anyio
async def test_logistics_requires_tracking_number_instead_of_order_id():
    with pytest.raises(ValidationError):
        await query_logistics.ainvoke({"order_id": "1001"})


@pytest.mark.anyio
async def test_order_tracking_number_can_query_logistics():
    order = await query_order.ainvoke({"order_id": "1001"})
    logistics = await query_logistics.ainvoke({"tracking_no": order["tracking_no"]})

    assert logistics["tracking_no"] == order["tracking_no"]
    assert logistics["current_location"] == "上海转运中心"
