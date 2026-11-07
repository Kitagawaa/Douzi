"""从补全后的问题中取得订单号，缺少有效订单时等待用户选择。"""

import re
from datetime import UTC, datetime, timedelta

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from app.graph.state import ConversationState
from app.tools.builtin.orders import MOCK_ORDERS


ORDER_SELECTION_TIMEOUT = timedelta(minutes=30)


async def fetch_order(state: ConversationState) -> dict:
    # 与课程一致，从 coref 补全后的问题中提取单号，支持“订单1002”这样的写法。
    question = state["resolved_query"] or state["messages"][-1].content
    match = re.search(r"(?<!\d)(\d{4,})(?!\d)", question)
    order_id = state["order_id"] or (match.group(1) if match else None)
    needs_selection = not any(item["order_id"] == order_id for item in MOCK_ORDERS)
    message_id = None
    if needs_selection:
        # 恢复时节点会重跑，中断前只读取数据，不写消息或创建工单。
        selection = interrupt({
            "type": "select_order", "orders": MOCK_ORDERS,
            "expires_at": (datetime.now(UTC) + ORDER_SELECTION_TIMEOUT).isoformat(),
        })
        order_id = selection["order_id"]
        message_id = selection["message_id"]
    order = next((item for item in MOCK_ORDERS if item["order_id"] == order_id), None)
    if order is None:
        raise ValueError("请选择列表中的模拟订单。")
    text = f"已选择模拟订单 {order_id}：{order['product_name']}。"
    return {
        "order_id": order_id, "order_data": order,
        # 选单记录已在恢复入口入库，这里只追加带相同主键的 State 消息。
        "messages": [HumanMessage(text, id=f"db-{message_id}")] if needs_selection else [],
        "route": "refund_flow",
        "trace": [*state["trace"], {
            "node": "fetch_order", "outcome": "selected" if needs_selection else "resolved",
        }],
    }
