from fastapi.testclient import TestClient

from platform_core.security.authentication import TenantContext, get_current_tenant
from services.api.main import create_app
from telephony.call_control import CallControlManager, CallQueueManager, call_control_manager


def _auth_override():
    return TenantContext(tenant_id="t-test", tenant_name="TestTenant")


def test_telephony_api_requires_auth():
    app = create_app()
    client = TestClient(app)
    resp = client.get("/v1/telephony/cdrs")
    assert resp.status_code == 401


def test_mocked_asterisk_lifecycle_and_edge_cases(tmp_path):
    app = create_app()
    app.dependency_overrides[get_current_tenant] = _auth_override
    client = TestClient(app)

    # Isolate CDR/survey paths for this test
    call_control_manager._cdr_path = tmp_path / "cdr.jsonl"
    call_control_manager._calls.clear()
    call_control_manager._cdrs.clear()

    # Missing call_uuid -> 404
    assert client.post("/v1/telephony/calls/missing-uuid/hold").status_code == 404
    assert client.post("/v1/telephony/calls/missing-uuid/resume").status_code == 404
    assert client.post("/v1/telephony/calls/missing-uuid/forward", json={"target_ext": "200"}).status_code == 404

    # Start call -> hold -> resume -> forward -> idempotent end
    call_control_manager.start_call("uuid-e2e-1", caller="+919876543210", queue="citizen_services", agent_ext="200")
    assert client.post("/v1/telephony/calls/uuid-e2e-1/hold").json()["state"] == "on_hold"
    assert client.post("/v1/telephony/calls/uuid-e2e-1/resume").json()["state"] == "active"
    assert client.post("/v1/telephony/calls/uuid-e2e-1/forward", json={"target_ext": "400"}).json()["target_ext"] == "400"

    cdr1 = call_control_manager.end_call("uuid-e2e-1")
    cdr2 = call_control_manager.end_call("uuid-e2e-1")  # repeated hangup
    assert cdr1 is cdr2
    assert len((tmp_path / "cdr.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 1

    # Invalid survey ratings -> 422
    assert client.post("/v1/telephony/survey", json={"call_uuid": "uuid-e2e-1", "rating": 0}).status_code == 422
    assert client.post("/v1/telephony/survey", json={"call_uuid": "uuid-e2e-1", "rating": 6}).status_code == 422

    # Valid survey -> 200
    s_resp = client.post("/v1/telephony/survey", json={"call_uuid": "uuid-e2e-1", "rating": 5, "comment": "Resolved"})
    assert s_resp.status_code == 200
    assert s_resp.json()["survey"]["rating"] == 5


def test_queue_fallback_when_all_agents_busy():
    qm = CallQueueManager({"welfare_schemes": ["200"]})
    assert qm.assign_agent("c1", "welfare_schemes") == "200"
    assert qm.assign_agent("c2", "welfare_schemes") is None
    assert qm.enqueue("c2", "welfare_schemes") == 1
