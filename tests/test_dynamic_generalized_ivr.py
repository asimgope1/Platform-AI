"""Verify all static/hardcoded IVR flows are removed and everything is dynamic & generalized."""
from __future__ import annotations

from pathlib import Path

from services.ivr.dynamic_config import (
    build_initial_snapshot,
    derive_helpline_name,
    validate_ivr_config,
)
from telephony.ivr_menu import IVRMenuStateMachine, IVRState, SERVICE_CATEGORIES
from telephony.ivr_prompts import SERVICE_MENUS, SERVICE_NAMES, WELCOME_AND_LANGUAGE


def test_no_hardcoded_domain_in_ivr_modules():
    root = Path(__file__).resolve().parent.parent
    checked_files = [
        root / "telephony" / "ivr_prompts.py",
        root / "telephony" / "ivr_menu.py",
        root / "telephony" / "ivr_audio_cache.py",
        root / "telephony" / "ivr_session.py",
        root / "services" / "ivr" / "dynamic_config.py",
        root / "providers" / "chat" / "ivr_mini_model.py",
    ]
    # Agri/other-domain leftovers must not reappear; Jana Seva is the active helpline.
    forbidden = ("bhoomi krishi", "pest_disease")
    for path in checked_files:
        content = path.read_text(encoding="utf-8").lower()
        for term in forbidden:
            assert term not in content, f"Hardcoded domain term '{term}' found in {path.name}"


def test_default_state_machine_starts_with_language_selection():
    assert SERVICE_CATEGORIES == {}
    m = IVRMenuStateMachine()
    state = m.start_call()
    assert state == IVRState.LANGUAGE_SELECTION
    # Pressing 9 still transfers to human agent
    new_state, action = m.process_dtmf("9")
    assert new_state == IVRState.HUMAN_TRANSFER
    assert action == "HUMAN_TRANSFER"


def test_direct_mode_still_skips_to_ai():
    m = IVRMenuStateMachine(direct_mode=True)
    assert m.start_call() == IVRState.AI_CONVERSATION


def test_baseline_snapshot_is_generalized_and_valid():
    snap = build_initial_snapshot()
    assert snap.helpline_name == "AI Helpline"
    assert snap.ivr_mode == "direct"
    assert snap.services == []
    assert validate_ivr_config(snap) == []
    # Fallback prompts are Jana Seva citizen services (plus complaint by voice).
    assert "jana seva" in WELCOME_AND_LANGUAGE.lower()
    assert "subhadra" in SERVICE_MENUS["en"].lower()
    assert "complaint" in SERVICE_MENUS["en"].lower()
    assert "general" in SERVICE_NAMES
    assert "subhadra" in SERVICE_NAMES


def test_derive_helpline_name_generalizes_any_guide():
    assert derive_helpline_name("City_Hospital_Patient_Guide.pdf") == "City Hospital Patient Helpline"
    assert derive_helpline_name("Bhoomi_Krishi_Odisha_Farming_Guide.pdf") == "Bhoomi Krishi Odisha Farming Helpline"
    assert derive_helpline_name("Acme_Support_Manual_v2.pdf") == "Acme Support"
    assert derive_helpline_name("") == "AI Helpline"


def test_dynamic_menu_mode_when_explicitly_enabled():
    dynamic_cats = {
        "1": {"key": "appointments", "label": "Appointments"},
        "2": {"key": "billing", "label": "Billing"},
    }
    m = IVRMenuStateMachine(service_categories=dynamic_cats, direct_mode=False)
    assert m.start_call() == IVRState.LANGUAGE_SELECTION
    assert m.process_dtmf("1") == (IVRState.SERVICE_SELECTION, "LANGUAGE_SELECTED")
    assert m.process_dtmf("2") == (IVRState.AI_CONVERSATION, "SERVICE_SELECTED")
    assert m.service_key == "billing"
    assert m.process_dtmf("0") == (IVRState.SERVICE_SELECTION, "MAIN_MENU")
