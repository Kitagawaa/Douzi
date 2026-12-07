from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """聊天请求。"""

    user_id: str = Field(min_length=1)
    conversation_id: int | None = Field(default=None, gt=0)
    message: str = Field(min_length=1)


class ResumeRequest(BaseModel):
    """提交订单选择或工单决定，由待处理中断确定所需字段。"""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1)
    conversation_id: int = Field(gt=0)
    interrupt_id: str = Field(min_length=1)
    order_id: str | None = Field(default=None, min_length=1)
    confirmed: bool | None = Field(default=None, strict=True)


class FeedbackRequest(BaseModel):
    """提交一条最终答复的点踩反馈。"""

    user_id: str = Field(min_length=1, max_length=64)
    message_id: int = Field(gt=0, le=9223372036854775807, strict=True)


class ConversationPreview(BaseModel):
    id: int
    preview: str | None


class ConversationMessage(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str


class CreateTicketRequest(BaseModel):
    """用户确认提交的工单表单。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(min_length=1)
    conversation_id: int = Field(gt=0)
    ticket_type: Literal["退款", "售后", "投诉", "咨询"]
    description: str = Field(min_length=1)
    order_id: str | None = Field(default=None, min_length=1)
    reason: Literal["七天无理由", "质量问题", "发错货", "不想要了", "其他"] | None = None
