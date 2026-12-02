import json

from telephony.intelligence.orchestrator import (
    AIEventTracker,
    ConversationMemory,
    DepartmentRouter,
)


def test_conversation_memory_and_summarisation():
    mem = ConversationMemory(max_turns=10)
    mem.add_turn("u1", "caller", "Tell me about Subhadra", intent="subhadra", sentiment="neutral", language="en")
    mem.add_turn("u1", "assistant", "Subhadra provides financial assistance.", intent="subhadra", language="en")
    mem.add_turn("u1", "caller", "Connect me to an agent", intent="human_agent", sentiment="frustrated", language="en")

    summary = mem.summarize_call("u1")
    assert summary["turn_count"] == 3
    assert summary["detected_intents"] == ["subhadra", "human_agent"]
    assert summary["last_sentiment"] == "frustrated"
    assert len(summary["caller_inquiries"]) == 2


def test_department_router_and_event_tracker(tmp_path):
    router = DepartmentRouter()
    res1 = router.route_call("c-10", "pan_card")
    assert res1["department"] == "identity_services"
    assert res1["assigned_extension"] == "400"

    res2 = router.route_call("c-11", "subhadra")
    assert res2["department"] == "welfare_schemes"
    assert res2["assigned_extension"] == "200"

    log_file = tmp_path / "ai_events.jsonl"
    tracker = AIEventTracker(log_path=str(log_file))
    ev = tracker.emit("department_routed", "c-10", res1)
    assert ev.event_type == "department_routed"
    assert len(tracker.get_events("c-10")) == 1

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["payload"]["assigned_extension"] == "400"
