from typing import Annotated

from langchain.tools import tool
from pydantic import Field, StringConstraints


@tool
async def query_logistics(
    tracking_no: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="物流单号，来自用户或 query_order 返回的 tracking_no；不能传订单号"),
    ],
) -> dict:
    """根据物流单号查询状态、位置、预计送达时间和轨迹。只有订单号时先调用 query_order 取得 tracking_no。返回 Mock 数据。"""
    return {
        "tracking_no": tracking_no, "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
        "timeline": [
            {"time": "第 1 天 10:00", "description": "包裹已揽收"},
            {"time": "第 2 天 08:00", "description": "到达上海转运中心"},
        ],
    }
