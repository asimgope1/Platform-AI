"""
Unit tests for IVR Menu State Machine and DTMF routing (generalized / storyline).
"""
import pytest
from telephony.ivr_menu import (
    IVRState,
    IVRMenuStateMachine,
    SUPPORTED_LANGUAGES,
)
from telephony.ivr_prompts import (
    WELCOME_AND_LANGUAGE,
    SERVICE_MENUS,
    LANGUAGE_CONFIRMATION,
    get_service_ack_prompt,
)

# Sample dynamic categories for menu-mode tests (not hardcoded in production module).
SAMPLE_SERVICES = {
    "1": {"key": "general_support", "label": "General Support"},
    "2": {"key": "complaint", "label": "Complaint"},
}


def test_initial_state():
    sm = IVRMenuStateMachine()
    assert sm.state == IVRState.WELCOME
    assert sm.language == "en"
    assert sm.retries == 0


def test_start_call_transition():
    sm = IVRMenuStateMachine()
    state = sm.start_call()
    assert state == IVRState.LANGUAGE_SELECTION
    assert sm.retries == 0


def test_start_call_direct_mode_skips_language():
    sm = IVRMenuStateMachine(direct_mode=True)
    state = sm.start_call()
    assert state == IVRState.AI_CONVERSATION


def test_language_selection_valid_digits():
    for digit, code in (("1", "en"), ("2", "hi"), ("3", "or")):
        sm = IVRMenuStateMachine()
        sm.start_call()
        state, action = sm.process_dtmf(digit)
        assert state == IVRState.SERVICE_SELECTION
        assert action == "LANGUAGE_SELECTED"
        assert sm.language == code


def test_language_selection_repeat_menu():
    sm = IVRMenuStateMachine()
    sm.start_call()
    state, action = sm.process_dtmf("0")
    assert state == IVRState.LANGUAGE_SELECTION
    assert action == "REPEAT_MENU"
    assert sm.retries == 0


def test_language_selection_invalid_and_max_retries():
    sm = IVRMenuStateMachine()
    sm.start_call()

    state, action = sm.process_dtmf("8")
    assert state == IVRState.LANGUAGE_SELECTION
    assert action == "INVALID_INPUT"
    assert sm.retries == 1

    state, action = sm.process_dtmf("7")
    assert state == IVRState.LANGUAGE_SELECTION
    assert action == "INVALID_INPUT"
    assert sm.retries == 2

    # Retry 3 -> Max exceeded, defaults to English and moves to SERVICE_SELECTION
    state, action = sm.process_dtmf("*")
    assert state == IVRState.SERVICE_SELECTION
    assert action == "MAX_RETRIES_EXCEEDED"
    assert sm.language == "en"
    assert sm.retries == 0


def test_language_nine_requests_human():
    sm = IVRMenuStateMachine()
    sm.start_call()
    state, action = sm.process_dtmf("9")
    assert state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"


def test_service_selection_valid_keys():
    for digit, expected_key in (("1", "general_support"), ("2", "complaint")):
        sm = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
        sm.start_call()
        sm.process_dtmf("1")  # English
        assert sm.state == IVRState.SERVICE_SELECTION

        state, action = sm.process_dtmf(digit)
        assert state == IVRState.AI_CONVERSATION
        assert action == "SERVICE_SELECTED"
        assert sm.service_key == expected_key
        assert sm.service_info is not None


def test_service_selection_human_transfer():
    sm = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm.start_call()
    sm.process_dtmf("2")  # Hindi
    state, action = sm.process_dtmf("9")
    assert state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"


def test_service_selection_repeat():
    sm = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm.start_call()
    sm.process_dtmf("3")  # Odia
    state, action = sm.process_dtmf("0")
    # 0 on topic menu → earlier language menu
    assert state == IVRState.LANGUAGE_SELECTION
    assert action == "BACK_TO_LANGUAGE"


def test_service_selection_max_retries_fallback():
    sm = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm.start_call()
    sm.process_dtmf("1")

    sm.process_dtmf("8")
    sm.process_dtmf("8")
    state, action = sm.process_dtmf("8")
    assert state == IVRState.AI_CONVERSATION
    assert action == "MAX_RETRIES_EXCEEDED"
    assert sm.service_key == "general_support"


def test_ai_conversation_state_transfer():
    sm = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm.start_call()
    sm.process_dtmf("1")
    sm.process_dtmf("1")
    assert sm.state == IVRState.AI_CONVERSATION

    state, action = sm.process_dtmf("9")
    assert state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"

    sm2 = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm2.start_call()
    sm2.process_dtmf("1")
    sm2.process_dtmf("1")
    state, action = sm2.process_dtmf("0")
    # 0 during AI → main topic menu
    assert state == IVRState.SERVICE_SELECTION
    assert action == "MAIN_MENU"

    sm3 = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm3.start_call()
    sm3.process_dtmf("1")
    sm3.process_dtmf("1")
    state, action = sm3.process_dtmf("5")
    assert action == "IGNORED"


def test_timeout_progression():
    sm = IVRMenuStateMachine()
    sm.start_call()

    state, action = sm.handle_timeout()
    assert state == IVRState.LANGUAGE_SELECTION
    assert action == "TIMEOUT_RETRY"
    assert sm.retries == 1

    state, action = sm.handle_timeout()
    assert state == IVRState.LANGUAGE_SELECTION
    assert action == "TIMEOUT_RETRY"
    assert sm.retries == 2

    state, action = sm.handle_timeout()
    assert state == IVRState.SERVICE_SELECTION
    assert action == "MAX_RETRIES_EXCEEDED"
    assert sm.language == "en"
    assert sm.retries == 0


def test_prompt_rendering():
    from telephony.ivr_prompts import LANGUAGE_CAPABILITY_BLURB

    en_ack = get_service_ack_prompt("en", "general")
    assert "General Assistance" in en_ack
    assert "how to apply" in en_ack.lower()
    assert "required documents" in en_ack.lower()
    assert "status" in en_ack.lower()

    assert "press one" in WELCOME_AND_LANGUAGE.lower()
    assert "press 0" in WELCOME_AND_LANGUAGE.lower()
    assert "register complaint" in SERVICE_MENUS["en"].lower()
    assert "voter id" in SERVICE_MENUS["en"].lower()
    # Language confirm is short; capability blurb is separate.
    assert "you have selected english" in LANGUAGE_CONFIRMATION["en"].lower()
    assert "subhadra" not in LANGUAGE_CONFIRMATION["en"].lower()
    assert "complaint" in LANGUAGE_CAPABILITY_BLURB["en"].lower()
    assert "jana seva" in WELCOME_AND_LANGUAGE.lower()
    assert "subhadra" in SERVICE_MENUS["en"].lower()
    assert "previous menu" in SERVICE_MENUS["en"].lower()


def test_press_zero_walks_back_menus():
    """Press 0 always returns to the previous menu level (and re-explains via session)."""
    sm = IVRMenuStateMachine(service_categories=SAMPLE_SERVICES)
    sm.start_call()
    assert sm.process_dtmf("0") == (IVRState.LANGUAGE_SELECTION, "REPEAT_MENU")

    sm.process_dtmf("1")  # English → service menu
    assert sm.state == IVRState.SERVICE_SELECTION
    assert sm.process_dtmf("0") == (IVRState.LANGUAGE_SELECTION, "BACK_TO_LANGUAGE")

    sm.process_dtmf("1")
    sm.process_dtmf("1")  # pick a service → AI
    assert sm.state == IVRState.AI_CONVERSATION
    assert sm.process_dtmf("0") == (IVRState.SERVICE_SELECTION, "MAIN_MENU")
    assert sm.service_key is None
