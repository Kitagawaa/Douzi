from app.config import Settings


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
