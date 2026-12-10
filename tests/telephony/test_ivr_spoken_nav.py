"""Spoken IVR navigation parity: change language, repeat, cancel, feedback close."""

from telephony.intent_router import detect_intent
from telephony.ivr_menu import IVRMenuStateMachine, IVRState
from telephony.ivr_prompts import (
    LANGUAGE_CONFIRMATION,
    LANGUAGE_CAPABILITY_BLURB,
    SATISFACTION_PROMPT,
    get_service_ack_prompt,
)
from telephony.ivr_session import is_hard_farewell, is_closing_turn
from services.ivr.jana_seva_topics import jana_seva_menu_lines, jana_seva_post_answer_followup


def test_change_language_requires_explicit_phrase():
    hit = detect_intent("please change language")
    assert hit.intent == "change_language"
    assert hit.is_global_command

    hit_hi = detect_intent("भाषा बदलो")
    assert hit_hi.intent == "change_language"

    # Bare "भाषा" alone must not fire mid-question.
    miss = detect_intent("भाषा क्या है")
    assert miss.intent != "change_language"


def test_repeat_and_cancel_intents():
    assert detect_intent("please repeat").intent == "repeat"
    assert detect_intent("repeat that").intent == "repeat"
    assert detect_intent("cancel").intent == "cancel"
    # Info question should not soft-cancel.
    assert detect_intent("how can I cancel my application?").intent != "cancel"


def test_repeat_ignores_mid_sentence_phir_se():
    assert detect_intent("फिर से कैसे apply करें").intent != "repeat"
    assert detect_intent("please apply again for caste").intent != "repeat"


def test_go_back_ignores_bare_previous():
    assert detect_intent("previous application status").intent != "go_back"
    assert detect_intent("go back").intent == "go_back"
    assert detect_intent("previous menu").intent == "go_back"
    assert detect_intent("take me back to the previous menu").intent == "go_back"
    assert detect_intent("I do the previous menu, go back to the previous").intent == "go_back"
    assert detect_intent("take me back").intent == "go_back"


def test_repeat_menu_and_help_intents():
    for phrase in (
        "repeat the menu",
        "Repeat this menu.",
        "please repeat this menu",
        "okay, repeat the menu again",
        "can you repeat this menu",
        "could you say the options again",
        "say that menu again",
        "say the options again",
        "play the menu again",
        "hear this menu again",
        "read the services again",
        "go over the menu",
        "menu again",
        "this menu again",
        "options once more",
        "again the menu",
        "again this menu please",
        "repeat menu",
        "replay the menu",
        "what are the options",
        "what's on the menu",
        "list the services",
        "hear the options",
        "Repeat the complete manual list.",
        "repeat the manual list",
        "repeat the complete menu list",
        "मेनू दोबारा बोलो",
        "फिर से मेनू",
        "ମେନୁ ପୁଣି",
        "ପୁଣି ମେନୁ",
    ):
        assert detect_intent(phrase).intent == "repeat_menu", phrase
        assert detect_intent(phrase).is_global_command, phrase
    # Answer-repeat must stay distinct from menu-repeat
    assert detect_intent("Please repeat.").intent == "repeat"
    assert detect_intent("say that again").intent == "repeat"
    assert detect_intent("what can you do").intent == "help_menu"
    assert detect_intent("how can you help").intent == "help_menu"
    assert detect_intent("I need help").intent == "help_menu"


def test_stt_aadhaar_and_manual_list_normalize():
    from services.knowledge.slm_mini_ivr_model import _normalize_stt_entities
    from telephony.voice_learning import is_non_informative_transcript

    assert "Aadhaar" in _normalize_stt_entities("Aadhaswara,")
    assert "menu list" in _normalize_stt_entities("Repeat the complete manual list.").lower()
    assert is_non_informative_transcript("Aadhaswara,") is False
    assert detect_intent("Repeat the complete manual list.").intent == "repeat_menu"


def test_spoken_menu_replies_include_options():
    from telephony.ivr_prompts import (
        spoken_help_menu_reply,
        spoken_main_menu_reply,
        spoken_no_previous_menu_reply,
        spoken_repeat_menu_reply,
    )

    main = spoken_main_menu_reply("en").lower()
    assert "going back" in main or "previous menu" in main
    assert "subhadra" in main
    assert "press 0" in main or "press 9" in main

    rep = spoken_repeat_menu_reply("en").lower()
    assert "repeat" in rep or "certainly" in rep
    assert "caste" in rep or "subhadra" in rep

    help_txt = spoken_help_menu_reply("en").lower()
    assert "help" in help_txt or "sure" in help_txt
    assert "aadhaar" in help_txt or "subhadra" in help_txt

    root = spoken_no_previous_menu_reply("en").lower()
    assert "no earlier menu" in root or "first menu" in root
    assert "english" in root and "press 1" in root


def test_cancel_ignores_bare_stop():
    assert detect_intent("stop").intent != "cancel"
    assert detect_intent("stop talking about caste").intent != "cancel"
    assert detect_intent("cancel").intent == "cancel"


def test_main_menu_and_go_back_still_work():
    assert detect_intent("take me to the main menu").intent == "main_menu"
    assert detect_intent("go back").intent == "go_back"


def test_language_confirm_is_short():
    en = LANGUAGE_CONFIRMATION["en"]
    assert "selected english" in en.lower()
    assert "subhadra" not in en.lower()
    assert "aadhaar" not in en.lower()
    # Capability content lives in the blurb, not the confirm.
    assert "subhadra" in LANGUAGE_CAPABILITY_BLURB["en"].lower()


def test_service_ack_guides_apply_docs_status():
    ack = get_service_ack_prompt("en", "bonafide_certificate", display_name="Bonafide Certificate")
    low = ack.lower()
    assert "bonafide certificate" in low
    assert "apply" in low
    assert "document" in low
    assert "status" in low


def test_spoken_voter_complaint_menu_wording():
    text = " ".join(jana_seva_menu_lines("en")).lower()
    assert "say voter id" in text
    assert "register complaint" in text
    assert "check complaint status" in text
    follow = jana_seva_post_answer_followup("en").lower()
    assert "would you also like" in follow
    assert "another question" in follow
    assert "eligibility" in follow or "documents" in follow
    assert "i support" not in follow
    full = jana_seva_post_answer_followup("en", full=True).lower()
    assert "register complaint" in full
    assert "check complaint status" in full
    assert "i support" in full
    assert "press 0" in full and "press 9" in full


def test_hard_farewell_phrases_still_detected():
    assert is_hard_farewell("bye")
    assert is_hard_farewell("nothing else")
    assert is_hard_farewell("hang up")


def test_satisfaction_prompt_blocks_closing_turn():
    prompt = SATISFACTION_PROMPT["en"]
    # While asking for a rating, do not treat the turn as a final close.
    assert is_closing_turn("bye", prompt) is False


def test_dtmf_nine_still_human_transfer_from_ai():
    m = IVRMenuStateMachine()
    m.state = IVRState.AI_CONVERSATION
    state, action = m.process_dtmf("9")
    assert state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"


def test_spoken_agent_intent_is_global():
    hit = detect_intent("please connect me to an agent")
    assert hit.intent == "human_agent"
    assert hit.is_global_command


def test_transfer_action_sets_human_transfer_state():
    """DTMF 9 from service + AI clears into HUMAN_TRANSFER for live handoff."""
    m = IVRMenuStateMachine(
        service_categories={"1": {"key": "subhadra", "label": "Subhadra"}}
    )
    m.start_call()
    m.process_dtmf("1")  # language
    state, action = m.process_dtmf("9")
    assert state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"

    m2 = IVRMenuStateMachine(
        service_categories={"1": {"key": "subhadra", "label": "Subhadra"}}
    )
    m2.start_call()
    m2.process_dtmf("1")
    m2.process_dtmf("1")
    assert m2.state == IVRState.AI_CONVERSATION
    state2, action2 = m2.process_dtmf("9")
    assert state2 == IVRState.HUMAN_TRANSFER
    assert action2 == "HUMAN_TRANSFER"


def test_service_selection_is_speech_listening_state():
    from telephony.ivr_session import IVRCallSession

    states = IVRCallSession.speech_listening_states()
    assert IVRState.SERVICE_SELECTION in states
    assert IVRState.AI_CONVERSATION in states
    assert IVRState.FEEDBACK in states
    assert IVRState.LANGUAGE_SELECTION not in states


def test_clear_feedback_pending_helper():
    """Leaving feedback must clear awaiting_feedback so digit 1 is not a rating."""
    from types import SimpleNamespace
    from telephony.ivr_session import IVRCallSession

    session = object.__new__(IVRCallSession)
    session.menu_machine = IVRMenuStateMachine()
    session.menu_machine.state = IVRState.FEEDBACK
    session.conv_state = SimpleNamespace(awaiting_feedback=True)

    session._clear_feedback_pending(next_state=IVRState.SERVICE_SELECTION)
    assert session.conv_state.awaiting_feedback is False
    assert session.menu_machine.state == IVRState.SERVICE_SELECTION


def test_feedback_press_zero_returns_to_service_menu():
    m = IVRMenuStateMachine()
    m.state = IVRState.FEEDBACK
    state, action = m.process_dtmf("0")
    assert state == IVRState.SERVICE_SELECTION
    assert action == "MAIN_MENU"


def test_skip_rating_phrases():
    from telephony.ivr_session import is_skip_rating

    assert is_skip_rating("skip")
    assert is_skip_rating("skip rating")
    assert is_skip_rating("no rating")
    assert is_skip_rating("don't want to rate")
    assert is_skip_rating("स्किप")
    assert is_skip_rating("how to apply for caste") is False


def test_truncate_for_repeat_keeps_short_tail():
    from telephony.ivr_session import IVRCallSession

    short = "Hello there."
    assert IVRCallSession._truncate_for_repeat(short) == short

    long = (
        "First sentence about eligibility and documents required for the certificate. "
        "Second sentence continues with fees and timelines for processing. "
        "Third sentence mentions collection centers and office hours. "
        "Fourth sentence is the closing guidance for the caller."
    )
    out = IVRCallSession._truncate_for_repeat(long, max_chars=180)
    assert len(out) <= 180
    assert "Fourth sentence" in out or out.endswith("…")


def test_promote_service_menu_to_ai():
    from types import SimpleNamespace
    from telephony.ivr_session import IVRCallSession

    session = object.__new__(IVRCallSession)
    session.menu_machine = IVRMenuStateMachine(
        service_categories={"1": {"key": "subhadra", "label": "Subhadra"}}
    )
    session.menu_machine.state = IVRState.SERVICE_SELECTION
    session.menu_machine.service_key = None
    session.menu_machine.service_info = None
    session.selected_service = None
    session.selected_language = "en"
    session._language = "en"
    session._history = []
    session.call_uuid = "test-uuid"
    session.conv_state = SimpleNamespace(service_category=None)
    session._menu_timeout_task = None

    def _noop_cancel():
        return None

    session._cancel_menu_timeout = _noop_cancel
    session._build_dynamic_system_prompt = lambda **kwargs: "sys"

    session._promote_service_menu_to_ai_if_needed()
    assert session.menu_machine.state == IVRState.AI_CONVERSATION
    assert session.selected_service == "general"
    assert session.conv_state.service_category == "general"
    assert len(session._history) >= 1
    assert getattr(session._history[0], "role", None) == "system"
