import json

from telephony.call_control import CallControlManager, CallMediaState, CallQueueManager


def test_skill_queue_and_multi_extension_assignment():
    qm = CallQueueManager({"citizen_services": ["200", "100"], "general": ["200", "100", "400"]})
    assert qm.enqueue("c1", "citizen_services") == 1
    assert qm.enqueue("c2", "citizen_services") == 2
    assert qm.enqueue("c3", "citizen_services") == 3

    assert qm.assign_agent("c1", "citizen_services") == "200"
    assert qm.assign_agent("c2", "citizen_services") == "100"
    assert qm.assign_agent("c3", "citizen_services") is None
    assert qm.queue_depth("citizen_services") == 1

    assert qm.release_agent("c1") == "200"
    assert qm.assign_agent("c3", "citizen_services") == "200"


def test_hold_resume_forward_recording_and_cdr(tmp_path):
    cdr_file = tmp_path / "cdr.jsonl"
    rec_dir = tmp_path / "recordings"
    ctrl = CallControlManager(cdr_path=str(cdr_file), recordings_dir=str(rec_dir))

    cdr = ctrl.start_call("call-1", caller="+919876543210", queue="citizen_services", agent_ext="200")
    assert ctrl.get_state("call-1") == CallMediaState.ACTIVE
    assert cdr.recording_path == str(rec_dir / "call-1.wav")

    assert ctrl.hold_call("call-1") is True
    assert ctrl.get_state("call-1") == CallMediaState.ON_HOLD
    assert ctrl.resume_call("call-1") is True
    assert ctrl.get_state("call-1") == CallMediaState.ACTIVE

    assert ctrl.forward_call("call-1", "400") is True
    assert ctrl.get_state("call-1") == CallMediaState.FORWARDED

    ended = ctrl.end_call("call-1")
    assert ended is not None
    assert ended.hold_count == 1
    assert ended.forwarded_to == "400"
    assert ended.disposition == "FORWARDED"
    assert ctrl.get_state("call-1") == CallMediaState.ENDED

    lines = cdr_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["call_uuid"] == "call-1"
    assert saved["hold_count"] == 1

    survey = ctrl.record_survey("call-1", 5, "Great help")
    assert survey["rating"] == 5
    assert (tmp_path / "surveys.jsonl").exists()
