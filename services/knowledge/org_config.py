"""Single-organization deployment configuration for the Universal Knowledge Platform."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class OrgDeploymentConfig:
    organization_name: str
    application_name: str
    default_language: str
    supported_languages: tuple[str, ...]
    embedding_model: str
    embedding_dimension: int
    max_upload_mb: int
    required_approvals: int
    legacy_tenant_id: str  # Used only for backward-compatible DB rows


def load_org_config() -> OrgDeploymentConfig:
    langs = tuple(
        x.strip()
        for x in os.getenv("SUPPORTED_LANGUAGES", "en,hi,or").split(",")
        if x.strip()
    )
    return OrgDeploymentConfig(
        organization_name=os.getenv("ORG_NAME", "Jana Seva Kendra"),
        application_name=os.getenv("APP_NAME", "Universal AI Knowledge Platform"),
        default_language=os.getenv("DEFAULT_LANGUAGE", "en"),
        supported_languages=langs or ("en", "hi", "or"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "768")),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
        required_approvals=int(os.getenv("REQUIRED_APPROVALS", "1")),
        legacy_tenant_id=os.getenv("DEFAULT_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9"),
    )
