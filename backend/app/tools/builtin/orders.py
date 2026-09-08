from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints

from app.tools.business import mock_order, mock_product


@tool
async def query_order(
    order_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="订单号，例如 1001"),
    ],
) -> dict:
    """根据订单号查询订单状态、金额、下单时间和商品名。返回 Mock 演示数据。"""
    return mock_order(order_id)


@tool
async def query_product(
    product_name: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="商品名称或关键词，例如 猫爬架"),
    ],
) -> dict:
    """根据商品名称查询价格、库存和规格。返回 Mock 演示数据。"""
    return mock_product(product_name)
