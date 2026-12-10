"""RBAC & Audit Logging for Benzfab SOW Governance (Section 1.6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {
        "view_analytics",
        "export_reports",
        "manage_call_flows",
        "manage_users",
        "view_audit_logs",
        "view_recordings",
        "handle_calls",
    },
    "supervisor": {
        "view_analytics",
        "export_reports",
        "view_audit_logs",
        "view_recordings",
        "handle_calls",
    },
    "agent": {
        "handle_calls",
    },
}


def has_permission(role: str, permission: str) -> bool:
    """Least-privilege RBAC check."""
    return permission in ROLE_PERMISSIONS.get((role or "").lower(), set())


@dataclass
class AuditEvent:
    actor_id: str
    actor_role: str
    action: str
    resource: str
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AuditLogger:
    """In-memory + exportable audit log store for configuration & data access events."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    def record(
        self,
        *,
        actor_id: str,
        actor_role: str,
        action: str,
        resource: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        evt = AuditEvent(
            actor_id=actor_id,
            actor_role=actor_role,
            action=action,
            resource=resource,
            details=details or {},
        )
        self._events.append(evt)
        return evt

    def list_events(self) -> list[AuditEvent]:
        return list(self._events)
