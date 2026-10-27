from random import Random
from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints


@tool
async def query_order(
    order_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="订单号，例如 1001"),
    ],
) -> dict:
    """根据订单号查询订单状态、金额、下单时间和商品名。返回 Mock 数据。"""
    rng = Random(order_id)
    return {
        "order_id": order_id, "status": "已发货",
        "amount": round(rng.uniform(50, 500), 2),
        "created_at": "2026-09-01 10:00:00",
        "product_name": rng.choice(["猫爬架", "宠物饮水机", "猫抓板"]),
    }


@tool
async def query_product(
    product_name: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="商品名称或关键词，例如 猫爬架"),
    ],
) -> dict:
    """根据商品名称查询价格和库存。返回 Mock 数据；型号规格请使用 query_faq 查询知识库。"""
    rng = Random(product_name)
    return {
        "product_name": product_name,
        "price": round(rng.uniform(50, 500), 2),
        "stock": rng.randint(0, 100),
        "specifications": {"型号": "标准款", "包装": "单件装"},
    }
