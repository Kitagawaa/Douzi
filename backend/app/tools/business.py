from langchain.tools import tool


@tool
def query_logistics(order_id: str) -> dict[str, str]:
    """根据订单号查询物流状态。"""
    return {
        "order_id": order_id,
        "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
    }
