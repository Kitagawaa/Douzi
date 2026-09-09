from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings


# engine 管理连接池；业务代码通过 session 操作数据库。
engine = create_async_engine(settings.database_url)

# 每次调用都会创建一个独立的异步数据库会话。
async_session_factory = async_sessionmaker(engine, expire_on_commit=False)
