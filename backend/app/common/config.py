from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MAX_AGENT_STEPS = 6  # 本轮 Agent 模型调用上限，包含最终答复。
MAX_AGENT_TOKENS = 12_000  # 本轮 Agent 累计输入与输出额度。
MAX_MODEL_OUTPUT_TOKENS = 1024  # 每次 Agent 调用的输出上限。


class Settings(BaseSettings):
    """应用配置。"""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    chat_api_key: str = Field(repr=False)
    chat_base_url: str = "https://api.siliconflow.cn/v1"
    chat_model: str = "deepseek-ai/DeepSeek-V4.1-Flash"
    model_context_window: int = Field(default=32_768, gt=0)  # 预算使用的保守窗口值，可按实际模型配置。
    recent_history_max_tokens: int = Field(default=2800, gt=0)  # 最近层原文的降级门槛。
    middle_history_max_tokens: int = Field(default=1200, gt=0)  # 中间层截短后的摘要触发门槛。
    # Embedding 与聊天模型使用同一个硅基流动账号和 chat_api_key。
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_dimensions: int = 1024
    # 精排与 Embedding 共用账号 Key，但使用独立接口和模型。
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # 本地运行后端时，通过宿主机端口连接 Milvus。
    milvus_uri: str = "http://localhost:19530"
    database_url: str = "postgresql+asyncpg://douzi:douzi@localhost:5432/douzi"


settings = Settings()
