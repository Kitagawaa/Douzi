from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.extract import get_extractor
from app.schemas.extract import AfterSalesTicket, RequestType
from main import app


def test_extract_returns_structured_ticket() -> None:
    ticket = AfterSalesTicket(
        order_id="MH20260701123",
        request_type=RequestType.REFUND,
        expected_solution="商品到货损坏，要求退款",
    )
    app.dependency_overrides[get_extractor] = lambda: RunnableLambda(
        lambda _: ticket
    )

    try:
        response = TestClient(app).post(
            "/api/extract",
            json={
                "text": "我上周买的猫爬架，订单号 MH20260701123，"
                "到货就散架了，我要退款"
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "order_id": "MH20260701123",
        "request_type": "退款",
        "expected_solution": "商品到货损坏，要求退款",
    }


def test_extract_returns_502_when_model_fails() -> None:
    def fail(_: dict) -> None:
        raise RuntimeError("上游服务不可用")

    app.dependency_overrides[get_extractor] = lambda: RunnableLambda(fail)

    try:
        response = TestClient(app).post(
            "/api/extract",
            json={"text": "我要退款"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert response.json() == {"detail": "信息提取失败，请稍后重试。"}


def test_extract_rejects_empty_text() -> None:
    response = TestClient(app).post(
        "/api/extract",
        json={"text": ""},
    )

    assert response.status_code == 422
