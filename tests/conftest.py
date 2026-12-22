import pymupdf
import pytest


@pytest.fixture
def make_pdf(tmp_path):
    """Create a small multi-page PDF. `pages` is a list of page texts (lines split on \\n).

    Lines starting with "# " are drawn in a large font so pymupdf4llm emits them as headings.
    """

    def _make(pages, name="sample.pdf"):
        doc = pymupdf.open()
        for text in pages:
            page = doc.new_page()
            y = 60
            for line in text.split("\n"):
                if line.startswith("# "):
                    page.insert_text((72, y), line[2:], fontsize=22)
                    y += 40
                else:
                    page.insert_text((72, y), line, fontsize=10)
                    y += 14
        path = tmp_path / name
        doc.save(path)
        return path

    return _make


# ---------------------------------------------------------------------------
# Postgres fixtures: a throwaway database per test session, migrated with Alembic.
# Tests using `db` are skipped when the server in TEST_DATABASE_URL is unreachable.
# ---------------------------------------------------------------------------
import uuid as _uuid

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from kanun_mitra.config import settings

_TABLES = "refresh_tokens, audit_events, chat_messages, chat_sessions, documents, organization_members, rule_books, organizations, users"


@pytest.fixture(scope="session")
def db_url():
    server = make_url(settings.TEST_DATABASE_URL)
    name = f"kanun_mitra_test_{_uuid.uuid4().hex[:8]}"
    admin = create_engine(server, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    except Exception as e:  # pragma: no cover - environment dependent
        admin.dispose()
        pytest.skip(f"Postgres not available for tests: {e}")

    url = server.set(database=name).render_as_string(hide_password=False)
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(settings.PROJECT_ROOT / "alembic.ini"))
    cfg.attributes["url"] = url
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")

    yield url

    from kanun_mitra.db import engine as db_engine

    if db_engine._engine is not None:
        db_engine._engine.dispose()
        db_engine._engine = None
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


@pytest.fixture
def db(db_url):
    """Point the app at the test database with empty tables; yields a session factory."""
    from kanun_mitra.db import configure_engine, session_scope
    from kanun_mitra.db import engine as db_engine

    if db_engine._engine is None or str(db_engine._engine.url.render_as_string(hide_password=False)) != db_url:
        configure_engine(db_url)
    with db_engine.get_engine().begin() as conn:
        conn.execute(text(f"TRUNCATE {_TABLES} RESTART IDENTITY CASCADE"))
    try:
        from kanun_mitra.ui.components import clear_org_caches

        clear_org_caches()
    except Exception:
        pass
    return session_scope


@pytest.fixture
def seeded(db):
    """Demo users + Default Organization (admin1 owner, employee1 member). Returns {username: session_user}."""
    from kanun_mitra.cli import cmd_seed_demo
    from kanun_mitra.services import users as user_svc

    cmd_seed_demo(None)
    with db() as session:
        return {u.username: u.to_session() for u in user_svc.list_users(session)}
