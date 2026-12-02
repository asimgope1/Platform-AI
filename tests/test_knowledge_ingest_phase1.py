"""Phase 1 tests for durable knowledge ingestion API & job worker."""

import pytest
from services.knowledge.job_worker import (
    MAX_UPLOAD_BYTES,
    compute_sha256,
    sanitize_filename,
    store_upload_securely,
    validate_upload,
)


def test_sanitize_filename_prevents_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("income guide (2026).pdf") == "income_guide__2026_.pdf"


def test_validate_upload_accepts_supported_formats() -> None:
    for ext, mime in [
        (".pdf", "application/pdf"),
        (".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        (".txt", "text/plain"),
        (".html", "text/html"),
    ]:
        name, resolved_mime = validate_upload(f"guide{ext}", mime, b"sample content")
        assert name == f"guide{ext}"
        assert resolved_mime == mime


def test_validate_upload_rejects_unsupported_format_and_empty_and_oversized() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        validate_upload("malware.exe", "application/octet-stream", b"abc")

    with pytest.raises(ValueError, match="empty"):
        validate_upload("guide.pdf", "application/pdf", b"")

    with pytest.raises(ValueError, match="maximum size"):
        validate_upload("big.pdf", "application/pdf", b"x" * (MAX_UPLOAD_BYTES + 1))

    with pytest.raises(ValueError, match="Unsupported MIME"):
        validate_upload("guide.pdf", "image/png", b"abc")


def test_sha256_and_tenant_isolated_storage(tmp_path, monkeypatch) -> None:
    import services.knowledge.job_worker as jw

    monkeypatch.setattr(jw, "UPLOAD_ROOT", tmp_path)
    payload = b"Income Certificate Official Guide v1"
    h1 = compute_sha256(payload)
    h2 = compute_sha256(payload)
    assert h1 == h2
    assert len(h1) == 64

    stored = store_upload_securely("tenant-1", "job-1", "guide.pdf", payload)
    assert stored.exists()
    assert stored.read_bytes() == payload
    assert "tenant-1" in str(stored)
