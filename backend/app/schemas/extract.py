from enum import Enum

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    """结构化提取请求。"""

    text: str = Field(min_length=1)


class RequestType(str, Enum):
    """用户的售后诉求类型。"""

    REFUND = "退款"
    EXCHANGE = "换货"
    REPAIR = "维修"
    COMPLAINT = "投诉"
    OTHER = "其他"


class AfterSalesTicket(BaseModel):
    """从用户售后描述中提取的结构化信息。"""

    order_id: str | None = Field(
        default=None,
        description="订单号；原文未提及时必须为 null，禁止编造",
    )
    request_type: RequestType = Field(description="用户的售后诉求类型")
    expected_solution: str = Field(description="用户期望的处理方案，用一句话概括")
