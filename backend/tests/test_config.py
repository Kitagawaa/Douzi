from app.common.config import Settings


def test_settings_loads_generic_chat_configuration(monkeypatch) -> None:
    monkeypatch.setenv("CHAT_API_KEY", "test-key")
    monkeypatch.setenv("CHAT_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("CHAT_MODEL", "example-model")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+asyncpg://douzi:douzi@localhost:5432/douzi",
    )

    settings = Settings(_env_file=None)

    assert settings.chat_api_key == "test-key"
    assert settings.chat_base_url == "https://example.com/v1"
    assert settings.chat_model == "example-model"
    assert settings.database_url == (
        "postgresql+asyncpg://douzi:douzi@localhost:5432/douzi"
    )


def test_settings_loads_embedding_and_milvus_configuration(monkeypatch) -> None:
    monkeypatch.setenv("CHAT_API_KEY", "shared-siliconflow-key")
    monkeypatch.setenv("EMBED_BASE_URL", "https://embedding.example.com/v1")
    monkeypatch.setenv("EMBED_MODEL", "example-embedding-model")
    monkeypatch.setenv("EMBED_DIMENSIONS", "768")
    monkeypatch.setenv("MILVUS_URI", "http://milvus.example.com:19530")

    settings = Settings(_env_file=None)

    assert settings.chat_api_key == "shared-siliconflow-key"
    assert settings.embed_base_url == "https://embedding.example.com/v1"
    assert settings.embed_model == "example-embedding-model"
    assert settings.embed_dimensions == 768
    assert settings.milvus_uri == "http://milvus.example.com:19530"


def test_settings_uses_selected_embedding_defaults(monkeypatch) -> None:
    monkeypatch.setenv("CHAT_API_KEY", "shared-siliconflow-key")
    for name in (
        "EMBED_BASE_URL",
        "EMBED_MODEL",
        "EMBED_DIMENSIONS",
        "MILVUS_URI",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.embed_base_url == "https://api.siliconflow.cn/v1"
    assert settings.embed_model == "Qwen/Qwen3-Embedding-0.6B"
    assert settings.embed_dimensions == 1024
    assert settings.milvus_uri == "http://localhost:19530"
