"""Lazy SQLAlchemy engine and a transactional session helper."""
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from kanun_mitra.config import settings

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def configure_engine(url: Optional[str] = None, **kwargs) -> Engine:
    """(Re)create the engine. Used at startup and by tests to point at a throwaway database."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = create_engine(url or settings.DATABASE_URL, pool_pre_ping=True, future=True, **kwargs)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        configure_engine()
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """Yield a session that commits on success and rolls back on error."""
    get_engine()
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
