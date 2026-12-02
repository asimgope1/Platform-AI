"""Phase 6: Knowledge Governance — Lifecycle, Approval, Atomic Publishing, Versioning & Rollback."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from services.knowledge.semantic_chunker import SemanticChunk


class GovernanceError(ValueError):
    """Raised on invalid lifecycle transitions, authorization failures, or incomplete versions."""


ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "uploaded": ("queued", "failed"),
    "queued": ("processing", "failed"),
    "processing": ("validation", "failed"),
    "validation": ("draft", "failed"),
    "draft": ("pending_approval", "archived", "failed"),
    "pending_approval": ("approved", "rejected", "draft"),
    "approved": ("published", "archived"),
    "published": ("superseded", "archived"),
    "superseded": ("published", "archived"),  # only via explicit rollback or archive
    "rejected": ("draft", "archived"),
    "failed": ("queued", "archived"),
    "archived": (),
}


@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    tenant_id: str
    organization_id: Optional[str]
    document_id: str
    version: str
    actor: str
    action: str
    reason: str
    timestamp: str


@dataclass
class ApprovalRecord:
    tenant_id: str
    organization_id: Optional[str]
    document_id: str
    document_version: str
    reviewer_id: str
    action: str
    comments: str
    previous_state: str
    resulting_state: str
    timestamp: str


@dataclass
class DocumentVersionRecord:
    document_id: str
    tenant_id: str
    organization_id: Optional[str]
    version: str
    status: str
    chunks: list[SemanticChunk] = field(default_factory=list)
    effective_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    change_reason: str = ""
    previous_version: Optional[str] = None
    approvals: list[ApprovalRecord] = field(default_factory=list)
    required_approvals: int = 1


class KnowledgeGovernanceService:
    """Thread-safe, tenant-isolated document lifecycle, approval, atomic publish & rollback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._versions: dict[tuple[str, str, str], DocumentVersionRecord] = {}
        self._audit_logs: list[AuditEvent] = []

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _log(
        self,
        *,
        tenant_id: str,
        organization_id: Optional[str],
        document_id: str,
        version: str,
        actor: str,
        action: str,
        reason: str,
    ) -> None:
        self._audit_logs.append(
            AuditEvent(
                event_id=str(uuid.uuid4()),
                tenant_id=tenant_id,
                organization_id=organization_id,
                document_id=document_id,
                version=version,
                actor=actor,
                action=action,
                reason=reason,
                timestamp=self._now(),
            )
        )

    def _get(self, tenant_id: str, document_id: str, version: str) -> DocumentVersionRecord:
        rec = self._versions.get((tenant_id, document_id, version))
        if rec is None:
            raise GovernanceError(f"Document {document_id} v{version} not found for tenant {tenant_id}")
        return rec

    def _transition(self, rec: DocumentVersionRecord, target: str) -> None:
        allowed = ALLOWED_TRANSITIONS.get(rec.status, ())
        if target not in allowed:
            raise GovernanceError(f"Invalid transition: {rec.status} -> {target}")
        rec.status = target

    def register_version(
        self,
        *,
        tenant_id: str,
        organization_id: Optional[str],
        document_id: str,
        version: str,
        chunks: list[SemanticChunk],
        actor: str,
        status: str = "draft",
        required_approvals: int = 1,
        change_reason: str = "Initial upload",
        previous_version: Optional[str] = None,
        effective_at: Optional[datetime] = None,
        expires_at: Optional[datetime] = None,
    ) -> DocumentVersionRecord:
        with self._lock:
            rec = DocumentVersionRecord(
                document_id=document_id,
                tenant_id=tenant_id,
                organization_id=organization_id,
                version=version,
                status=status,
                chunks=chunks,
                effective_at=effective_at,
                expires_at=expires_at,
                change_reason=change_reason,
                previous_version=previous_version,
                required_approvals=required_approvals,
            )
            self._versions[(tenant_id, document_id, version)] = rec
            self._log(
                tenant_id=tenant_id,
                organization_id=organization_id,
                document_id=document_id,
                version=version,
                actor=actor,
                action="REGISTER_VERSION",
                reason=change_reason,
            )
            return rec

    def submit_for_approval(self, *, tenant_id: str, document_id: str, version: str, actor: str) -> DocumentVersionRecord:
        with self._lock:
            rec = self._get(tenant_id, document_id, version)
            self._transition(rec, "pending_approval")
            self._log(
                tenant_id=tenant_id,
                organization_id=rec.organization_id,
                document_id=document_id,
                version=version,
                actor=actor,
                action="SUBMIT_FOR_APPROVAL",
                reason="Submitted for review",
            )
            return rec

    def approve_version(
        self,
        *,
        tenant_id: str,
        document_id: str,
        version: str,
        reviewer_id: str,
        comments: str = "Approved",
    ) -> DocumentVersionRecord:
        with self._lock:
            rec = self._get(tenant_id, document_id, version)
            if rec.status != "pending_approval":
                raise GovernanceError(f"Cannot approve version in status '{rec.status}'")
            if any(a.reviewer_id == reviewer_id and a.action == "approve" for a in rec.approvals):
                raise GovernanceError("Reviewer has already approved this version")
            prev = rec.status
            rec.approvals.append(
                ApprovalRecord(
                    tenant_id=tenant_id,
                    organization_id=rec.organization_id,
                    document_id=document_id,
                    document_version=version,
                    reviewer_id=reviewer_id,
                    action="approve",
                    comments=comments,
                    previous_state=prev,
                    resulting_state="approved" if len(rec.approvals) + 1 >= rec.required_approvals else "pending_approval",
                    timestamp=self._now(),
                )
            )
            if len([a for a in rec.approvals if a.action == "approve"]) >= rec.required_approvals:
                self._transition(rec, "approved")
            self._log(
                tenant_id=tenant_id,
                organization_id=rec.organization_id,
                document_id=document_id,
                version=version,
                actor=reviewer_id,
                action="APPROVE",
                reason=comments,
            )
            return rec

    def reject_version(
        self,
        *,
        tenant_id: str,
        document_id: str,
        version: str,
        reviewer_id: str,
        reason: str,
    ) -> DocumentVersionRecord:
        if not (reason or "").strip():
            raise GovernanceError("Rejection reason is mandatory")
        with self._lock:
            rec = self._get(tenant_id, document_id, version)
            prev = rec.status
            self._transition(rec, "rejected")
            rec.approvals.append(
                ApprovalRecord(
                    tenant_id=tenant_id,
                    organization_id=rec.organization_id,
                    document_id=document_id,
                    document_version=version,
                    reviewer_id=reviewer_id,
                    action="reject",
                    comments=reason,
                    previous_state=prev,
                    resulting_state="rejected",
                    timestamp=self._now(),
                )
            )
            self._log(
                tenant_id=tenant_id,
                organization_id=rec.organization_id,
                document_id=document_id,
                version=version,
                actor=reviewer_id,
                action="REJECT",
                reason=reason,
            )
            return rec

    def _validate_chunks_ready(self, rec: DocumentVersionRecord) -> None:
        if not rec.chunks:
            raise GovernanceError("Cannot publish document version with zero chunks")
        for c in rec.chunks:
            if not c.embedding or len(c.embedding) != 768:
                raise GovernanceError(f"Chunk {c.chunk_id} missing valid 768-dim embedding")

    def publish_version(
        self,
        *,
        tenant_id: str,
        document_id: str,
        version: str,
        actor: str,
    ) -> DocumentVersionRecord:
        with self._lock:
            rec = self._get(tenant_id, document_id, version)
            if rec.status != "approved":
                raise GovernanceError(f"Only 'approved' versions can be published (current: '{rec.status}')")
            self._validate_chunks_ready(rec)

            # Atomically supersede any currently published version of this document
            for (tid, did, _), other in self._versions.items():
                if tid == tenant_id and did == document_id and other.status == "published":
                    other.status = "superseded"
                    for c in other.chunks:
                        c.status = "superseded"
                    self._log(
                        tenant_id=tenant_id,
                        organization_id=other.organization_id,
                        document_id=document_id,
                        version=other.version,
                        actor=actor,
                        action="SUPERSEDE",
                        reason=f"Superseded by v{version}",
                    )

            self._transition(rec, "published")
            for c in rec.chunks:
                c.status = "published"
            self._log(
                tenant_id=tenant_id,
                organization_id=rec.organization_id,
                document_id=document_id,
                version=version,
                actor=actor,
                action="PUBLISH",
                reason=f"Published v{version}",
            )
        try:
            from services.ivr.publication_hook import schedule_ivr_update_on_publish

            svc_key = (rec.chunks[0].subcategory or rec.chunks[0].category) if rec.chunks else "general"
            schedule_ivr_update_on_publish(
                document_id=document_id,
                document_version=version,
                service_key=svc_key,
                service_name=svc_key.replace("_", " ").title(),
                intent_mapping=svc_key,
                verified_facts_count=len(rec.chunks),
            )
        except Exception:
            pass
        return rec

    def rollback_version(
        self,
        *,
        tenant_id: str,
        document_id: str,
        target_version: str,
        actor: str,
        reason: str,
    ) -> DocumentVersionRecord:
        if not (reason or "").strip():
            raise GovernanceError("Rollback reason is mandatory")
        with self._lock:
            target = self._get(tenant_id, document_id, target_version)
            if target.status != "superseded":
                raise GovernanceError(f"Can only roll back to a 'superseded' version (got '{target.status}')")
            self._validate_chunks_ready(target)

            for (tid, did, _), other in self._versions.items():
                if tid == tenant_id and did == document_id and other.status == "published":
                    other.status = "superseded"
                    for c in other.chunks:
                        c.status = "superseded"

            target.status = "published"
            for c in target.chunks:
                c.status = "published"
            self._log(
                tenant_id=tenant_id,
                organization_id=target.organization_id,
                document_id=document_id,
                version=target_version,
                actor=actor,
                action="ROLLBACK",
                reason=reason,
            )
            return target

    def get_active_chunks(self, tenant_id: str, now: Optional[datetime] = None) -> list[SemanticChunk]:
        """Return only published, effective, non-expired chunks for a tenant."""
        ref = now or datetime.now(timezone.utc)
        out: list[SemanticChunk] = []
        for (tid, _, _), rec in self._versions.items():
            if tid != tenant_id or rec.status != "published":
                continue
            if rec.effective_at and ref < rec.effective_at:
                continue
            if rec.expires_at and ref > rec.expires_at:
                continue
            out.extend(rec.chunks)
        return out

    def get_audit_history(self, tenant_id: str, document_id: Optional[str] = None) -> tuple[AuditEvent, ...]:
        """Return immutable tuple of audit events scoped to tenant_id."""
        return tuple(
            e for e in self._audit_logs
            if e.tenant_id == tenant_id and (document_id is None or e.document_id == document_id)
        )
