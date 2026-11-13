from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    # Agent 与历史预算统一在这里定义；环境变量只覆盖这些默认值。
    model_context_window: int = Field(default=1_000_000, gt=0)  # 当前默认模型约 1M 窗口，换模型时同步配置。
    max_agent_steps: int = Field(default=6, gt=0)  # 本轮最多调用模型的次数，包含最终答复。
    max_model_output_tokens: int = Field(default=1024, gt=0)  # 每次 Agent 调用的输出上限。
    summary_max_output_tokens: int = Field(default=512, gt=0)  # 每次历史摘要的输出上限。
    chars_per_token: float = Field(default=1.2, gt=0)  # 估算时多少字符折算成一个 token。
    recent_history_max_tokens: int = Field(default=2800, gt=0)  # 最近层原文的降级门槛。
    middle_history_max_tokens: int = Field(default=1200, gt=0)  # 中间层截短后的摘要触发门槛。
    chat_run_timeout: float = Field(default=90, gt=0)  # 单次聊天处理秒数，不含等待用户确认。
    coref_timeout: float = Field(default=30, gt=0)  # 指代补全请求的超时秒数。
    summary_timeout: float = Field(default=30, gt=0)  # 历史摘要请求的超时秒数。

    # 三项齐备时才向自托管 Langfuse 发送追踪数据。
    langfuse_base_url: str = ""
    langfuse_public_key: str = Field(default="", repr=False)
    langfuse_secret_key: str = Field(default="", repr=False)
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

    mcp_logistics_url: str = "http://127.0.0.1:8101/mcp"
    mcp_aftersales_url: str = "http://127.0.0.1:8102/mcp"
    mcp_discovery_timeout: float = Field(default=3.0, gt=0)
    mcp_tool_timeout: float = Field(default=5.0, gt=0)


settings = Settings()
