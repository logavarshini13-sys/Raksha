"""Initial schema migration including PostGIS/pgvector setup on PostgreSQL.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-01
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS postgis;")
        op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    from app.db.models import Base as ModelsBase  # noqa: F401

    ModelsBase.metadata.create_all(bind=bind)

    if bind.dialect.name == "postgresql":
        op.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id VARCHAR(36) PRIMARY KEY,
                source_doc VARCHAR(255) NOT NULL,
                section VARCHAR(255),
                content TEXT NOT NULL,
                embedding vector(768),
                metadata JSONB DEFAULT '{}'::jsonb
            );
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP TABLE IF EXISTS knowledge_chunks;")
    from app.db.models import Base as ModelsBase

    ModelsBase.metadata.drop_all(bind=bind)
