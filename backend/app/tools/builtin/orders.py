from random import Random
from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints


# 选单列表和查单工具共用这三条固定模拟订单。
MOCK_ORDERS = [
    {
        "order_id": "1001",
        "product_name": "自动饮水机",
        "product_model": "MH-W20",
        "amount": 199.0,
        "status": "已签收",
        "created_at": "2026-10-27",
        "signed_at": "2026-11-01",
        "tracking_no": "SF635299210266",
        "is_mock": True,
    },
    {
        "order_id": "1002",
        "product_name": "智能猫砂盆 Lite",
        "product_model": "MH-LP50",
        "amount": 1299.0,
        "status": "运输中",
        "created_at": "2026-11-02",
        "signed_at": "",
        "tracking_no": "SF635299210267",
        "is_mock": True,
    },
    {
        "order_id": "1003",
        "product_name": "自动喂食器 基础版",
        "product_model": "MH-FD10",
        "amount": 259.0,
        "status": "待付款",
        "created_at": "2026-11-04",
        "signed_at": "",
        "tracking_no": "",
        "is_mock": True,
    },
]


@tool
async def query_order(
    order_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="订单号，例如 1001"),
    ],
) -> dict:
    """根据订单号查询订单信息及物流单号 tracking_no。查询物流前可先用此工具取得单号，返回 Mock 数据。"""
    order = next((item for item in MOCK_ORDERS if item["order_id"] == order_id), None)
    if order is None:
        return {"order_id": order_id, "found": False, "message": "未找到该模拟订单。", "is_mock": True}
    return order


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
