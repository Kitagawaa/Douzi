def test_query_logistics_returns_mock_information() -> None:
    from app.tools.business import query_logistics

    result = query_logistics.invoke({"order_id": "1001"})

    assert result == {
        "order_id": "1001",
        "status": "运输中",
        "current_location": "上海转运中心",
        "estimated_delivery": "预计明天送达",
    }
