"""Single-organization RBAC and hashed API key management (Phase 7)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {
        "knowledge:read",
        "knowledge:ingest",
        "knowledge:review",
        "knowledge:approve",
        "knowledge:publish",
        "knowledge:rollback",
        "knowledge:admin",
    },
    "knowledge_manager": {
        "knowledge:read",
        "knowledge:ingest",
        "knowledge:review",
        "knowledge:publish",
    },
    "reviewer": {
        "knowledge:read",
        "knowledge:review",
        "knowledge:approve",
    },
    "read_only": {"knowledge:read"},
    "api_client": {"knowledge:read"},
}


@dataclass
class APIKeyRecord:
    key_id: str
    key_hash: str
    role: str
    scopes: set[str] = field(default_factory=set)
    expires_at: Optional[datetime] = None
    revoked: bool = False


class APIKeyStore:
    """In-memory / pluggable hashed API key store with rotation, expiry, and revocation."""

    def __init__(self) -> None:
        self._keys_by_hash: dict[str, APIKeyRecord] = {}
        self._keys_by_id: dict[str, APIKeyRecord] = {}

    @staticmethod
    def hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def issue_key(
        self,
        *,
        role: str,
        scopes: Optional[set[str]] = None,
        ttl_days: Optional[int] = None,
    ) -> tuple[str, APIKeyRecord]:
        if role not in ROLE_PERMISSIONS:
            raise ValueError(f"Unknown role: {role}")
        raw_key = f"ukp_{secrets.token_urlsafe(24)}"
        key_hash = self.hash_key(raw_key)
        key_id = f"key_{secrets.token_hex(6)}"
        exp = (datetime.now(timezone.utc) + timedelta(days=ttl_days)) if ttl_days else None
        rec = APIKeyRecord(
            key_id=key_id,
            key_hash=key_hash,
            role=role,
            scopes=scopes if scopes is not None else set(ROLE_PERMISSIONS[role]),
            expires_at=exp,
        )
        self._keys_by_hash[key_hash] = rec
        self._keys_by_id[key_id] = rec
        return raw_key, rec

    def revoke_key(self, key_id: str) -> None:
        rec = self._keys_by_id.get(key_id)
        if rec:
            rec.revoked = True

    def rotate_key(self, old_key_id: str) -> tuple[str, APIKeyRecord]:
        old = self._keys_by_id.get(old_key_id)
        if not old:
            raise ValueError(f"Key {old_key_id} not found")
        old.revoked = True
        return self.issue_key(role=old.role, scopes=set(old.scopes))

    def authenticate(self, raw_key: str) -> Optional[APIKeyRecord]:
        candidate = self.hash_key(raw_key)
        rec = None
        for stored_hash, r in self._keys_by_hash.items():
            if hmac.compare_digest(stored_hash, candidate):
                rec = r
                break
        if not rec or rec.revoked:
            return None
        if rec.expires_at and datetime.now(timezone.utc) > rec.expires_at:
            return None
        return rec

    def has_permission(self, rec: APIKeyRecord, permission: str) -> bool:
        return permission in rec.scopes and permission in ROLE_PERMISSIONS.get(rec.role, set())
