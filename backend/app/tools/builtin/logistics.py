from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints


@tool
async def query_logistics(
    order_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="用于查询物流状态和轨迹的订单号，例如 1001"),
    ],
) -> dict:
    """根据订单号查询物流状态、位置、预计送达时间和时间线。返回 Mock 数据。"""
    return {
        "order_id": order_id, "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
        "timeline": [
            {"time": "第 1 天 10:00", "description": "包裹已揽收"},
            {"time": "第 2 天 08:00", "description": "到达上海转运中心"},
        ],
    }
