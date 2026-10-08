from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置。"""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    chat_api_key: str
    chat_base_url: str = "https://api.siliconflow.cn/v1"
    chat_model: str = "deepseek-ai/DeepSeek-V4-Flash"
    # Embedding 与聊天模型使用同一个硅基流动账号和 chat_api_key。
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_dimensions: int = 1024
    # COSINE 相似度最低分；依据当前模型的召回评估调整。
    retrieval_min_score: float = Field(default=0.57, ge=-1, le=1)
    # 本地运行后端时，通过宿主机端口连接 Milvus。
    milvus_uri: str = "http://localhost:19530"
    database_url: str = "postgresql+asyncpg://douzi:douzi@localhost:5432/douzi"


settings = Settings()
