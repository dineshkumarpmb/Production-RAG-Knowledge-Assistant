from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from sqlalchemy import URL, create_engine, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.db.access import RlsContext, rls_session_info


def sync_url(url: str) -> URL:
    """The API uses async drivers; the worker and Alembic use the sync equivalent."""
    parsed = make_url(url)
    if parsed.drivername == "sqlite+aiosqlite":
        return parsed.set(drivername="sqlite")
    return parsed  # psycopg 3 serves both sync and async from the same URL


@lru_cache
def get_async_engine() -> AsyncEngine:
    settings = get_settings()
    pool: dict[str, Any] = {}
    if not settings.database_url.startswith("sqlite"):
        # One hybrid search holds up to three connections at once (keyword, vector, hydrate)
        # next to the request's own, so the default pool (5 + 10) queues under load.
        pool = {
            "pool_size": settings.db_pool_size,
            "max_overflow": settings.db_max_overflow,
            "pool_timeout": settings.db_pool_timeout_seconds,
        }
    return create_async_engine(settings.database_url, pool_pre_ping=True, **pool)


@lru_cache
def get_async_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_async_engine(), expire_on_commit=False)


@lru_cache
def get_sync_sessionmaker() -> sessionmaker[Session]:
    """Sessions for the ingestion worker: system scope, so row-level security lets it process
    every tenant's documents. API sessions get a per-user scope instead (see api.deps)."""
    engine = create_engine(sync_url(get_settings().database_url), pool_pre_ping=True)
    return sessionmaker(engine, expire_on_commit=False, info=rls_session_info(RlsContext.system()))


async def get_db() -> AsyncIterator[AsyncSession]:
    async with get_async_sessionmaker()() as session:
        yield session
