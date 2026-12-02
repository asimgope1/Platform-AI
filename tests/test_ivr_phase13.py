"""Phase 13 tests: Dynamic IVR configuration, audio gate, per-call snapshots, and rollback."""

import asyncio

from services.ivr.dynamic_config import (
    IVRConfigRegistry,
    generate_and_verify_audio,
    generate_proposed_config,
    validate_ivr_config,
)


def test_call_snapshot_isolation_across_activation():
    reg = IVRConfigRegistry()
    v1_snapshot = reg.get_active()
    call_a_snapshot = v1_snapshot  # Call A starts on V1

    proposed, warnings = generate_proposed_config(
        v1_snapshot,
        document_id="doc-bank-1",
        document_version="1.0",
        service_key="banking_services",
        service_name="Banking Services",
        intent_mapping="banking_services",
        verified_facts_count=5,
    )
    assert proposed is not None
    assert warnings == []
    assert asyncio.run(generate_and_verify_audio(proposed, lambda _t, _l: b"\x01\x02" * 64)) is True

    reg.register_version(proposed)
    ok, errs = reg.activate(proposed.version_id)
    assert ok is True
    assert errs == []

    # Call A still uses V1; Call B gets V2
    assert call_a_snapshot.version_id == "v1-baseline"
    assert reg.get_active().version_id == proposed.version_id


def test_tts_failure_leaves_active_menu_unchanged():
    reg = IVRConfigRegistry()
    v1 = reg.get_active()
    proposed, _ = generate_proposed_config(
        v1,
        document_id="doc-health-1",
        document_version="1.0",
        service_key="health_services",
        service_name="Health Services",
        intent_mapping="health_services",
        verified_facts_count=3,
    )
    assert proposed is not None

    def failing_odia_tts(_text: str, lang: str):
        if lang == "or":
            raise RuntimeError("Odia TTS unavailable")
        return b"\x01\x02" * 64

    ok_audio = asyncio.run(generate_and_verify_audio(proposed, failing_odia_tts))
    assert ok_audio is False
    assert proposed.audio_status == "failed"

    reg.register_version(proposed)
    ok_act, errs = reg.activate(proposed.version_id)
    assert ok_act is False
    assert reg.get_active().version_id == "v1-baseline"


def test_insufficient_facts_does_not_invent_service():
    reg = IVRConfigRegistry()
    proposed, warnings = generate_proposed_config(
        reg.get_active(),
        document_id="doc-brief",
        document_version="1.0",
        service_key="brief_service",
        service_name="Brief Service",
        intent_mapping="brief_service",
        verified_facts_count=0,
    )
    assert proposed is None
    assert len(warnings) == 1


def test_rollback_restores_previous_version():
    reg = IVRConfigRegistry()
    v1 = reg.get_active()
    proposed, _ = generate_proposed_config(
        v1,
        document_id="doc-edu",
        document_version="1.0",
        service_key="education_services",
        service_name="Education Services",
        intent_mapping="education_services",
        verified_facts_count=4,
    )
    assert proposed is not None
    asyncio.run(generate_and_verify_audio(proposed, lambda _t, _l: b"\x01\x02" * 64))
    reg.register_version(proposed)
    reg.activate(proposed.version_id)
    assert reg.get_active().version_id == proposed.version_id

    ok, _ = reg.rollback("v1-baseline")
    assert ok is True
    assert reg.get_active().version_id == "v1-baseline"


def test_db_persistent_config_lifecycle_and_concurrency():
    import pytest
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from storage.database import Base
    from services.ivr.dynamic_config import (
        activate_config,
        create_draft_config,
        ensure_initial_config,
        get_active_config,
        list_config_versions,
        rollback_config,
    )

    async def _run():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

        async with SessionLocal() as s:
            v1 = await ensure_initial_config(s)
            v1_again = await ensure_initial_config(s)
            assert v1.version_id == v1_again.version_id == "v1-baseline"

            # Create V2 draft with verified audio
            v2, _ = generate_proposed_config(
                v1,
                document_id="doc-db-1",
                document_version="1.0",
                service_key="banking_db",
                service_name="Banking DB",
                intent_mapping="banking_db",
                verified_facts_count=3,
            )
            assert v2 is not None
            v2.audio_status = "verified"
            await create_draft_config(s, v2, created_by="admin")

            # Invalid draft rejected
            bad = generate_proposed_config(
                v1,
                document_id="doc-bad",
                document_version="1.0",
                service_key="bad_svc",
                service_name="Bad",
                intent_mapping="",
                verified_facts_count=0,
            )[0]
            assert bad is None

            # Activate V2
            ok, errs = await activate_config(s, v2.version_id)
            assert ok is True and errs == []
            active = await get_active_config(s)
            assert active is not None and active.version_id == v2.version_id

            # Only 1 active version
            versions = await list_config_versions(s)
            assert sum(1 for v in versions if v.status == "active") == 1

            # Failed activation leaves active unchanged
            ok_bad, _ = await activate_config(s, "non-existent")
            assert ok_bad is False
            assert (await get_active_config(s)).version_id == v2.version_id

            # Rollback to V1
            ok_rb, _ = await rollback_config(s, "v1-baseline")
            assert ok_rb is True
            assert (await get_active_config(s)).version_id == "v1-baseline"

        await engine.dispose()

    asyncio.run(_run())


def test_step3_audio_preparation_validation_and_retry():
    from services.ivr.audio_preparation import is_valid_pcm_s16le, prepare_ivr_config_audio

    assert is_valid_pcm_s16le(b"") is False
    assert is_valid_pcm_s16le(b"\x01\x02\x03") is False  # odd length
    assert is_valid_pcm_s16le(b"\x01\x02" * 32) is True

    reg = IVRConfigRegistry()
    v2, _ = generate_proposed_config(
        reg.get_active(),
        document_id="doc-audio-1",
        document_version="1.0",
        service_key="audio_test_svc",
        service_name="Audio Test Service",
        intent_mapping="audio_test_svc",
        verified_facts_count=2,
    )
    assert v2 is not None

    # 1. Partial failure (Odia fails)
    def fail_odia(_t: str, lang: str):
        if lang == "or":
            raise RuntimeError("Odia TTS down")
        return b"\x01\x02" * 32

    res1 = asyncio.run(prepare_ivr_config_audio(v2, fail_odia))
    assert res1.ready is False
    assert res1.per_language_status["or"] == "failed"
    assert v2.audio_status == "failed"

    # 2. Retry succeeds and is idempotent
    res2 = asyncio.run(prepare_ivr_config_audio(v2, lambda _t, _l: b"\x01\x02" * 32))
    assert res2.ready is True
    assert v2.audio_status == "verified"

    res3 = asyncio.run(prepare_ivr_config_audio(v2, lambda _t, _l: b"\x01\x02" * 32))
    assert res3.ready is True
    assert all(st in ("cached", "verified") for st in res3.per_language_status.values())


def test_step4_ivr_session_snapshot_isolation():
    from unittest.mock import MagicMock
    from telephony.ivr_session import IVRCallSession
    from services.ivr.dynamic_config import ivr_config_registry

    # Call A starts on current active version
    call_a = IVRCallSession(ws=MagicMock(), orchestrator=MagicMock(), audio_service=MagicMock())
    v1_id = call_a.ivr_config_version_id

    # Activate V2 while Call A is running
    v2, _ = generate_proposed_config(
        ivr_config_registry.get_active(),
        document_id="doc-snap-2",
        document_version="1.0",
        service_key="snap_svc",
        service_name="Snapshot Service",
        intent_mapping="snap_svc",
        verified_facts_count=3,
    )
    assert v2 is not None
    v2.audio_status = "verified"
    ivr_config_registry.register_version(v2)
    ok, _ = ivr_config_registry.activate(v2.version_id)
    assert ok is True

    # Call A still has V1; Call B gets V2
    assert call_a.ivr_config_version_id == v1_id
    call_b = IVRCallSession(ws=MagicMock(), orchestrator=MagicMock(), audio_service=MagicMock())
    assert call_b.ivr_config_version_id == v2.version_id

    # Restore baseline for clean state
    ivr_config_registry.rollback("v1-baseline")


def test_step4_1_dtmf_routing_uses_snapshot_and_db_fallback():
    from telephony.ivr_menu import IVRMenuStateMachine, IVRState
    from services.ivr.dynamic_config import load_active_snapshot_for_call

    custom_cats = {
        "7": {"key": "custom_banking", "label": "Custom Banking", "description": "Banking", "intent": "custom_banking"}
    }
    sm = IVRMenuStateMachine(service_categories=custom_cats)
    sm.start_call()
    sm.process_dtmf("1")
    state, action = sm.process_dtmf("7")
    assert state == IVRState.AI_CONVERSATION
    assert action == "SERVICE_SELECTED"
    assert sm.service_key == "custom_banking"

    class _BrokenSession:
        async def execute(self, *_a, **_kw):
            raise RuntimeError("DB offline")

    fallback = asyncio.run(load_active_snapshot_for_call(_BrokenSession()))
    assert fallback.version_id == "v1-baseline"


def test_step5_publication_hook_idempotency_and_failure_isolation():
    from services.ivr.publication_hook import _PUBLISHED_JOBS, run_ivr_update_job
    from services.ivr.dynamic_config import ivr_config_registry

    _PUBLISHED_JOBS.clear()
    ivr_config_registry.rollback("v1-baseline")

    # 1. TTS failure leaves V1 active
    job_fail = asyncio.run(
        run_ivr_update_job(
            document_id="doc-pub-fail",
            document_version="1.0",
            service_key="fail_svc",
            service_name="Fail Service",
            intent_mapping="fail_svc",
            verified_facts_count=3,
            tts_fn=lambda _t, lang: b"" if lang == "or" else b"\x01\x02" * 32,
        )
    )
    assert job_fail.status == "failed"
    assert ivr_config_registry.get_active().version_id == "v1-baseline"

    # 2. Successful job activates V2 and duplicate event is idempotent
    job1 = asyncio.run(
        run_ivr_update_job(
            document_id="doc-pub-ok",
            document_version="1.0",
            service_key="ok_svc",
            service_name="OK Service",
            intent_mapping="ok_svc",
            verified_facts_count=4,
            tts_fn=lambda _t, _l: b"\x01\x02" * 32,
        )
    )
    job2 = asyncio.run(
        run_ivr_update_job(
            document_id="doc-pub-ok",
            document_version="1.0",
            service_key="ok_svc",
            service_name="OK Service",
            intent_mapping="ok_svc",
            verified_facts_count=4,
            tts_fn=lambda _t, _l: b"\x01\x02" * 32,
        )
    )
    assert job1.status == "completed"
    assert job2 is job1
    assert ivr_config_registry.get_active().version_id == job1.generated_version_id

    ivr_config_registry.rollback("v1-baseline")


def test_step5_1_concurrent_duplicate_and_failed_retry():
    from services.ivr.publication_hook import _PUBLISHED_JOBS, run_ivr_update_job
    from services.ivr.dynamic_config import ivr_config_registry

    _PUBLISHED_JOBS.clear()
    ivr_config_registry.rollback("v1-baseline")

    # 1. Failed job can be retried after transient TTS failure
    j_fail = asyncio.run(
        run_ivr_update_job(
            document_id="doc-retry",
            document_version="1.0",
            service_key="retry_svc",
            service_name="Retry Service",
            intent_mapping="retry_svc",
            verified_facts_count=2,
            tts_fn=lambda _t, _l: b"",
        )
    )
    assert j_fail.status == "failed"

    j_ok = asyncio.run(
        run_ivr_update_job(
            document_id="doc-retry",
            document_version="1.0",
            service_key="retry_svc",
            service_name="Retry Service",
            intent_mapping="retry_svc",
            verified_facts_count=2,
            tts_fn=lambda _t, _l: b"\x01\x02" * 32,
        )
    )
    assert j_ok.status == "completed"

    # 2. Concurrent duplicate scheduling runs once
    async def _concurrent():
        return await asyncio.gather(
            run_ivr_update_job(
                document_id="doc-conc",
                document_version="1.0",
                service_key="conc_svc",
                service_name="Concurrent Service",
                intent_mapping="conc_svc",
                verified_facts_count=2,
                tts_fn=lambda _t, _l: b"\x01\x02" * 32,
            ),
            run_ivr_update_job(
                document_id="doc-conc",
                document_version="1.0",
                service_key="conc_svc",
                service_name="Concurrent Service",
                intent_mapping="conc_svc",
                verified_facts_count=2,
                tts_fn=lambda _t, _l: b"\x01\x02" * 32,
            ),
        )

    r1, r2 = asyncio.run(_concurrent())
    assert r1 is r2
    assert r1.status in ("completed", "skipped")
    ivr_config_registry.rollback("v1-baseline")


def test_step6_ivr_config_api_rbac_and_rollback():
    from fastapi.testclient import TestClient
    from services.api.main import app
    from services.knowledge.auth import APIKeyRecord
    from api.routes.universal_knowledge_api import get_key_store

    store = get_key_store()
    ro_key, _ = store.issue_key(role="read_only")
    adm_key, _ = store.issue_key(role="admin")

    client = TestClient(app)

    # 1. Unauthenticated rejected
    r_unauth = client.get("/api/v1/ivr/config")
    assert r_unauth.status_code in (401, 403)

    # 2. Read-only can read, cannot activate or rollback
    r_read = client.get("/api/v1/ivr/config", headers={"X-API-Key": ro_key})
    assert r_read.status_code == 200
    assert r_read.json()["version_id"] == "v1-baseline"

    r_forbid = client.post(
        "/api/v1/ivr/config/rollback/v1-baseline",
        headers={"X-API-Key": ro_key},
    )
    assert r_forbid.status_code == 403

    # 3. Admin can validate and rollback
    r_val = client.post(
        "/api/v1/ivr/config/validate",
        headers={"X-API-Key": adm_key},
    )
    assert r_val.status_code == 200
    assert r_val.json()["valid"] is True

    r_rb = client.post(
        "/api/v1/ivr/config/rollback/v1-baseline?reason=audit_test",
        headers={"X-API-Key": adm_key},
    )
    assert r_rb.status_code == 200
    assert r_rb.json()["action"] == "rollback"
    assert r_rb.json()["reason"] == "audit_test"
