"""After every answer the call must stay interactive (follow-up prompt), and
DTMF 0 during a call must go back to the previous menu and re-explain it.

Guards the user complaint: 'after answering the AI gets silent' and
'handoff doesn't actually end the call'."""
from telephony.ivr_menu import IVRMenuStateMachine, IVRState


def test_dtmf_zero_returns_to_previous_menu_during_ai_conversation():
    m = IVRMenuStateMachine()
    m.state = IVRState.AI_CONVERSATION
    new_state, action = m.process_dtmf("0")
    # AI → previous service menu (session re-explains options).
    assert new_state == IVRState.SERVICE_SELECTION, new_state
    assert action == "MAIN_MENU", action


def test_dtmf_nine_still_requests_human_in_ai_conversation():
    m = IVRMenuStateMachine()
    m.state = IVRState.AI_CONVERSATION
    new_state, action = m.process_dtmf("9")
    assert new_state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"


def test_other_digits_ignored_in_ai_conversation():
    m = IVRMenuStateMachine()
    m.state = IVRState.AI_CONVERSATION
    new_state, action = m.process_dtmf("5")
    assert new_state == IVRState.AI_CONVERSATION
    assert action == "IGNORED"
