"""UAT Benchmark: RBAC, Audit Logging, and >=85% Intent Classification Accuracy (Section 2.1A)."""

from providers.chat.ivr_mini_model import ivr_mini_brain
from services.knowledge.rbac_audit import AuditLogger, has_permission


def test_rbac_least_privilege_and_audit_log():
    assert has_permission("admin", "manage_users") is True
    assert has_permission("supervisor", "export_reports") is True
    assert has_permission("supervisor", "manage_users") is False
    assert has_permission("agent", "handle_calls") is True
    assert has_permission("agent", "view_recordings") is False
    assert has_permission("unknown", "handle_calls") is False

    audit = AuditLogger()
    evt = audit.record(
        actor_id="sup-01",
        actor_role="supervisor",
        action="export_csv",
        resource="call_analytics",
        details={"rows": 120},
    )
    assert evt.action == "export_csv"
    assert len(audit.list_events()) == 1


def test_uat_intent_classification_accuracy_above_85_pct():
    labelled = [
        ("hello", "greeting"),
        ("hi there", "greeting"),
        ("I want to file a complaint", "complaint"),
        ("register a grievance for water supply", "complaint"),
        ("what is my complaint status", "status"),
        ("check status of my ticket", "status"),
        ("thank you bye", "closing"),
        ("goodbye", "closing"),
    ]
    correct = 0
    for text, expected in labelled:
        low = text.lower()
        if expected == "greeting" and ivr_mini_brain._is_greeting_intent(low):
            correct += 1
        elif expected == "complaint" and ivr_mini_brain._is_complaint_register_intent(low):
            correct += 1
        elif expected == "status" and ivr_mini_brain._is_complaint_status_intent(low):
            correct += 1
        elif expected == "closing" and ivr_mini_brain._is_closing_intent(low):
            correct += 1
    accuracy = correct / len(labelled)
    assert accuracy >= 0.85, f"Intent accuracy {accuracy:.2%} < 85%"
