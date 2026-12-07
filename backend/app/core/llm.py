from langchain_openai import ChatOpenAI

from app.common.config import settings


def get_chat_model() -> ChatOpenAI:
    """根据当前配置创建聊天模型。"""
    return ChatOpenAI(
        api_key=settings.chat_api_key,
        base_url=settings.chat_base_url,
        model=settings.chat_model,
        stream_usage=True,
    )
