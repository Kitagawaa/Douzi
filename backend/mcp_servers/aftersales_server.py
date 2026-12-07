"""提供模拟在保和退货进度查询，默认监听本机 8102 端口。"""

import os
from datetime import date
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field, StringConstraints


mcp = FastMCP(
    "aftersales", host="127.0.0.1",
    port=int(os.environ.get("MCP_AFTERSALES_PORT", "8102")),
    stateless_http=True, json_response=True,
)

OrderId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1),
    Field(description="用户或会话历史中明确的订单号；缺少时先询问用户，不能猜测"),
]


@mcp.tool()
async def query_warranty(order_id: OrderId) -> dict:
    """根据订单号直接查询模拟在保状态和到期时间，无需先查订单或填写申请表；只读查询，不发起维修，不用于解答通用保修政策。"""
    # 固定记录便于重复查询；是否在保根据到期日判断。
    expiry = {"1001": "2027-11-01", "1002": None, "1003": None}
    if order_id not in expiry:
        return {"order_id": order_id, "found": False, "message": "未找到该模拟订单的保修记录。", "is_mock": True}
    expires_at = expiry[order_id]
    status = "尚未生效" if expires_at is None else (
        "在保" if date.today() <= date.fromisoformat(expires_at) else "已过保"
    )
    return {"order_id": order_id, "warranty_status": status, "expires_at": expires_at, "is_mock": True}


@mcp.tool()
async def query_return_status(order_id: OrderId) -> dict:
    """根据订单号直接查询已申请退货的模拟处理进度，无需先查订单或填写申请表；只读查询，不申请或执行退货，不用于解答通用退货政策。"""
    records = {"1001": "退货商品已收到，等待质检", "1002": "暂无退货申请", "1003": "暂无退货申请"}
    if order_id not in records:
        return {"order_id": order_id, "found": False, "message": "未找到该模拟订单的退货记录。", "is_mock": True}
    return {"order_id": order_id, "return_status": records[order_id], "is_mock": True}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
