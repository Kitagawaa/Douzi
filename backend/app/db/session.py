from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.common.config import settings


# engine 管理连接池；业务代码通过 session 操作数据库。
engine = create_async_engine(settings.database_url)

# 每次调用都会创建一个独立的异步数据库会话。
async_session = async_sessionmaker(engine, expire_on_commit=False)


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """统一管理会话：正常结束提交，异常退出回滚，最后关闭会话。"""
    async with async_session.begin() as session:
        # 将会话交给调用方；退出调用方的代码块后，由上下文管理器完成清理。
        yield session
