from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints

from app.tools.business import mock_logistics


@tool
async def query_logistics(
    order_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="用于查询物流状态和轨迹的订单号，例如 1001"),
    ],
) -> dict:
    """根据订单号查询物流状态、位置、预计送达时间和时间线。返回 Mock 演示数据。"""
    return mock_logistics(order_id)
