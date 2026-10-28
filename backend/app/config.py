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
    # 精排与 Embedding 共用账号 Key，但使用独立接口和模型。
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # 单路召回数、融合候选数与 RRF 平滑参数独立配置。
    retrieval_recall_k: int = Field(default=50, ge=1, le=16384)
    retrieval_fusion_k: int = Field(default=50, ge=1, le=16384)
    retrieval_rrf_k: int = Field(default=60, ge=1, le=16384)
    retrieval_rerank_top_k: int = Field(default=10, ge=1, le=16384)
    # 最高精排分的整批证据门槛；依据项目标注样例校准。
    retrieval_rerank_min_score: float = Field(default=0.3, ge=0, le=1)
    # FAQ 改写默认关闭；启用后超时或异常回退原话。
    query_rewrite_enabled: bool = False
    # 本地运行后端时，通过宿主机端口连接 Milvus。
    milvus_uri: str = "http://localhost:19530"
    database_url: str = "postgresql+asyncpg://douzi:douzi@localhost:5432/douzi"


settings = Settings()
