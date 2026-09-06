from langchain_openai import ChatOpenAI

from app.config import settings


def create_chat_model() -> ChatOpenAI:
    """根据当前配置创建聊天模型。"""
    return ChatOpenAI(
        api_key=settings.siliconflow_api_key,
        base_url=settings.siliconflow_base_url,
        model=settings.siliconflow_model,
    )
