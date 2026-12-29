"""Add domains and knowledge_sources tables plus nullable domain_id/source_id FKs.

Additive-only migration: preserves all existing tenants, documents, and
document_chunks (no rewrite or re-embedding).

Revision ID: 008_domains_and_sources
Revises: 007_guide_profiles
Create Date: 2026-12-29 18:35:00.000000
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "008_domains_and_sources"
down_revision: Union[str, None] = "007_guide_profiles"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _has_table(inspector: sa.Inspector, table: str) -> bool:
    return table in set(inspector.get_table_names())


def _has_column(inspector: sa.Inspector, table: str, column: str) -> bool:
    if not _has_table(inspector, table):
        return False
    return column in {c["name"] for c in inspector.get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)

    if not _has_table(insp, "domains"):
        op.create_table(
            "domains",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
            sa.Column("slug", sa.String(100), nullable=False),
            sa.Column("name", sa.String(150), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column("system_instructions", sa.Text(), nullable=True),
            sa.Column("default_language", sa.String(16), nullable=False, server_default="en"),
            sa.Column("supported_languages", sa.Text(), nullable=False, server_default='["en", "hi", "or"]'),
            sa.Column("provider_config_json", sa.Text(), nullable=True),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
            sa.UniqueConstraint("tenant_id", "slug", name="uq_domains_tenant_slug"),
        )
        op.create_index("ix_domains_tenant_id", "domains", ["tenant_id"])
        op.create_index("ix_domains_slug", "domains", ["slug"])
        op.create_index("ix_domains_tenant_active", "domains", ["tenant_id", "is_active"])

    insp = sa.inspect(bind)
    if not _has_table(insp, "knowledge_sources"):
        op.create_table(
            "knowledge_sources",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
            sa.Column("domain_id", sa.String(36), sa.ForeignKey("domains.id", ondelete="CASCADE"), nullable=False),
            sa.Column(
                "category_id",
                sa.String(36),
                sa.ForeignKey("knowledge_categories.id", ondelete="SET NULL"),
                nullable=True,
            ),
            sa.Column("source_type", sa.String(32), nullable=False, server_default="manual"),
            sa.Column("name", sa.String(200), nullable=False),
            sa.Column("uri_or_ref", sa.Text(), nullable=True),
            sa.Column("sync_config_json", sa.Text(), nullable=True),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.create_index("ix_knowledge_sources_tenant_id", "knowledge_sources", ["tenant_id"])
        op.create_index("ix_knowledge_sources_domain_id", "knowledge_sources", ["domain_id"])
        op.create_index("ix_knowledge_sources_category_id", "knowledge_sources", ["category_id"])
        op.create_index("ix_knowledge_sources_tenant_domain", "knowledge_sources", ["tenant_id", "domain_id"])

    insp = sa.inspect(bind)
    if _has_table(insp, "documents"):
        if not _has_column(insp, "documents", "domain_id"):
            op.add_column("documents", sa.Column("domain_id", sa.String(36), nullable=True))
            op.create_index("ix_documents_domain_id", "documents", ["domain_id"])
            op.create_foreign_key("fk_documents_domain_id", "documents", "domains", ["domain_id"], ["id"], ondelete="SET NULL")
        if not _has_column(insp, "documents", "source_id"):
            op.add_column("documents", sa.Column("source_id", sa.String(36), nullable=True))
            op.create_index("ix_documents_source_id", "documents", ["source_id"])
            op.create_foreign_key(
                "fk_documents_source_id", "documents", "knowledge_sources", ["source_id"], ["id"], ondelete="SET NULL"
            )

    if _has_table(insp, "knowledge_categories") and not _has_column(insp, "knowledge_categories", "domain_id"):
        op.add_column("knowledge_categories", sa.Column("domain_id", sa.String(36), nullable=True))
        op.create_index("ix_knowledge_categories_domain_id", "knowledge_categories", ["domain_id"])
        op.create_foreign_key(
            "fk_knowledge_categories_domain_id",
            "knowledge_categories",
            "domains",
            ["domain_id"],
            ["id"],
            ondelete="SET NULL",
        )

    if _has_table(insp, "knowledge_ingestion_jobs"):
        if not _has_column(insp, "knowledge_ingestion_jobs", "domain_id"):
            op.add_column("knowledge_ingestion_jobs", sa.Column("domain_id", sa.String(36), nullable=True))
            op.create_index("ix_knowledge_ingestion_jobs_domain_id", "knowledge_ingestion_jobs", ["domain_id"])
            op.create_foreign_key(
                "fk_knowledge_ingestion_jobs_domain_id",
                "knowledge_ingestion_jobs",
                "domains",
                ["domain_id"],
                ["id"],
                ondelete="SET NULL",
            )
        if not _has_column(insp, "knowledge_ingestion_jobs", "source_id"):
            op.add_column("knowledge_ingestion_jobs", sa.Column("source_id", sa.String(36), nullable=True))
            op.create_index("ix_knowledge_ingestion_jobs_source_id", "knowledge_ingestion_jobs", ["source_id"])
            op.create_foreign_key(
                "fk_knowledge_ingestion_jobs_source_id",
                "knowledge_ingestion_jobs",
                "knowledge_sources",
                ["source_id"],
                ["id"],
                ondelete="SET NULL",
            )


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)

    if _has_table(insp, "knowledge_ingestion_jobs"):
        if _has_column(insp, "knowledge_ingestion_jobs", "source_id"):
            op.drop_constraint("fk_knowledge_ingestion_jobs_source_id", "knowledge_ingestion_jobs", type_="foreignkey")
            op.drop_index("ix_knowledge_ingestion_jobs_source_id", table_name="knowledge_ingestion_jobs")
            op.drop_column("knowledge_ingestion_jobs", "source_id")
        if _has_column(insp, "knowledge_ingestion_jobs", "domain_id"):
            op.drop_constraint("fk_knowledge_ingestion_jobs_domain_id", "knowledge_ingestion_jobs", type_="foreignkey")
            op.drop_index("ix_knowledge_ingestion_jobs_domain_id", table_name="knowledge_ingestion_jobs")
            op.drop_column("knowledge_ingestion_jobs", "domain_id")

    if _has_table(insp, "knowledge_categories") and _has_column(insp, "knowledge_categories", "domain_id"):
        op.drop_constraint("fk_knowledge_categories_domain_id", "knowledge_categories", type_="foreignkey")
        op.drop_index("ix_knowledge_categories_domain_id", table_name="knowledge_categories")
        op.drop_column("knowledge_categories", "domain_id")

    if _has_table(insp, "documents"):
        if _has_column(insp, "documents", "source_id"):
            op.drop_constraint("fk_documents_source_id", "documents", type_="foreignkey")
            op.drop_index("ix_documents_source_id", table_name="documents")
            op.drop_column("documents", "source_id")
        if _has_column(insp, "documents", "domain_id"):
            op.drop_constraint("fk_documents_domain_id", "documents", type_="foreignkey")
            op.drop_index("ix_documents_domain_id", table_name="documents")
            op.drop_column("documents", "domain_id")

    if _has_table(insp, "knowledge_sources"):
        op.drop_table("knowledge_sources")
    if _has_table(insp, "domains"):
        op.drop_table("domains")
