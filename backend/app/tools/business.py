"""可复现的演示数据；不访问模型、数据库或会话。"""
from random import Random


def mock_order(order_id: str) -> dict:
    rng = Random(order_id)
    return {
        "order_id": order_id, "status": "已发货",
        "amount": round(rng.uniform(50, 500), 2),
        "created_at": "2026-09-01 10:00:00",
        "product_name": rng.choice(["猫爬架", "宠物饮水机", "猫抓板"]),
    }


def mock_product(product_name: str) -> dict:
    rng = Random(product_name)
    return {
        "product_name": product_name,
        "price": round(rng.uniform(50, 500), 2),
        "stock": rng.randint(0, 100),
        "specifications": {"型号": "标准款", "包装": "单件装"},
    }


def mock_logistics(order_id: str) -> dict:
    return {
        "order_id": order_id, "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
        "timeline": [
            {"time": "演示第 1 天 10:00", "description": "包裹已揽收"},
            {"time": "演示第 2 天 08:00", "description": "到达上海转运中心"},
        ],
    }
