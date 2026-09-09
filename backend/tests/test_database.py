from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import async_session_factory, engine


def test_database_engine_uses_configured_postgresql() -> None:
    assert engine.url.drivername == "postgresql+asyncpg"
    assert engine.url.database == "douzi"


def test_database_session_factory_creates_async_sessions() -> None:
    session = async_session_factory()

    assert isinstance(session, AsyncSession)

