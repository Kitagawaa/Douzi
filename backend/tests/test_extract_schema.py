import pytest
from pydantic import ValidationError

from app.schemas.extract import AfterSalesTicket, RequestType


def test_after_sales_ticket_accepts_missing_order_id() -> None:
    ticket = AfterSalesTicket(
        order_id=None,
        request_type=RequestType.REFUND,
        expected_solution="用户要求退款",
    )

    assert ticket.model_dump(mode="json") == {
        "order_id": None,
        "request_type": "退款",
        "expected_solution": "用户要求退款",
    }


def test_after_sales_ticket_rejects_unknown_request_type() -> None:
    with pytest.raises(ValidationError):
        AfterSalesTicket(
            order_id="MH20260701123",
            request_type="退钱",
            expected_solution="用户要求退款",
        )
