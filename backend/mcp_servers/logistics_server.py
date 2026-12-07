"""提供模拟物流查询，默认通过本机 8101 端口接收 MCP 请求。"""

import os
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field, StringConstraints


mcp = FastMCP(
    "logistics", host="127.0.0.1",
    port=int(os.environ.get("MCP_LOGISTICS_PORT", "8101")),
    stateless_http=True, json_response=True,
)


@mcp.tool()
async def query_logistics(
    tracking_no: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(description="物流单号，来自用户、会话历史或订单查询结果的 tracking_no；不能传订单号"),
    ],
) -> dict:
    """根据物流单号查询模拟状态、位置、预计送达时间和轨迹。已知物流单号时直接查询；只有订单号时，先通过订单查询取得物流单号；两者都缺少时询问用户。不用于解答通用物流政策。"""
    return {
        "tracking_no": tracking_no, "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
        "timeline": [
            {"time": "第 1 天 10:00", "description": "包裹已揽收"},
            {"time": "第 2 天 08:00", "description": "到达上海转运中心"},
        ],
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
