from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """聊天请求。"""

    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
