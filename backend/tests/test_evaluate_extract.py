from evals.evaluate_extract import evaluate_result


def test_evaluate_result_accepts_matching_order_id_and_request_type() -> None:
    expected = {
        "order_id": "MH20260701123",
        "request_type": "退款",
    }
    actual = {
        "order_id": "MH20260701123",
        "request_type": "退款",
        "expected_solution": "与标注用词不同也不影响自动评分",
    }

    assert evaluate_result(actual, expected) == []


def test_evaluate_result_reports_each_mismatch() -> None:
    expected = {
        "order_id": None,
        "request_type": "维修",
    }
    actual = {
        "order_id": "MH0001",
        "request_type": "其他",
        "expected_solution": "用户需要帮助",
    }

    assert evaluate_result(actual, expected) == [
        "order_id: 期望 None，实际 'MH0001'",
        "request_type: 期望 '维修'，实际 '其他'",
    ]
