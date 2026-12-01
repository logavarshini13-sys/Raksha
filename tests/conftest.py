"""Shared pytest fixtures for DISASTER-X backend tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient


@pytest.fixture(scope="session", autouse=True)
def configure_test_env(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Point database and storage to isolated temporary test paths."""
    tmp_dir: Path = tmp_path_factory.mktemp("disaster_x_test")
    db_path = tmp_dir / "test.db"
    os.environ["APP_ENV"] = "test"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    os.environ["SECRET_KEY"] = "test-secret-key-at-least-32-characters-long"
    os.environ["LOCAL_STORAGE_DIR"] = str(tmp_dir / "storage")

    from app.core.config import get_settings
    from app.db.session import reset_engine

    get_settings.cache_clear()
    reset_engine()


@pytest.fixture()
async def api_client() -> AsyncIterator[AsyncClient]:
    """Yield an AsyncClient wired to the FastAPI app with initialized DB tables."""
    from app.db.session import init_db
    from app.main import create_app

    init_db()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
