from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """聊天请求。"""

    user_id: str = Field(min_length=1)
    conversation_id: int | None = Field(default=None, gt=0)
    message: str = Field(min_length=1)
