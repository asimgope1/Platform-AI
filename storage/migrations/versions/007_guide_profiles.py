"""Add guide_profiles table for auto-generated per-tenant guide profiles.

Revision ID: 007_guide_profiles
Revises: 006_complaints_table
Create Date: 2026-12-07 16:30:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "007_guide_profiles"
down_revision: Union[str, None] = "006_complaints_table"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if "guide_profiles" in set(sa.inspect(bind).get_table_names()):
        return
    op.create_table(
        "guide_profiles",
        sa.Column("tenant_id", sa.String(36), primary_key=True),
        sa.Column("version", sa.String(32), nullable=False),
        sa.Column("profile_json", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("guide_profiles")
