from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from scrip.config import get_settings
from scrip.db.models import POSTGIS_DDL, Base

log = logging.getLogger(__name__)
_engine: Engine | None = None
_Session: sessionmaker | None = None


def get_engine() -> Engine:
    global _engine, _Session
    if _engine is None:
        url = get_settings().database_url
        kw = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False}
        _engine = create_engine(url, **kw)
        _Session = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def is_postgis() -> bool:
    return get_engine().dialect.name == "postgresql"


def init_db() -> None:
    eng = get_engine()
    Base.metadata.create_all(eng)
    if eng.dialect.name == "postgresql":
        try:
            with eng.begin() as c:
                for stmt in POSTGIS_DDL:
                    c.execute(text(stmt))
            log.info("PostGIS geography columns + GiST indexes ensured")
        except Exception as e:  # noqa: BLE001 - plain PostgreSQL without PostGIS still works (lat/lon columns)
            log.warning("PostGIS unavailable (%s); spatial columns skipped", str(e).splitlines()[0])


@contextmanager
def session_scope() -> Iterator[Session]:
    get_engine()
    s = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def get_session() -> Iterator[Session]:  # FastAPI dependency
    get_engine()
    s = _Session()
    try:
        yield s
    finally:
        s.close()
