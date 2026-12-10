"""
Dynamic Call & Optional Menu State Machine.
No hardcoded domain service categories — services and greetings are populated
dynamically from ingested guides/data via `services.ivr.dynamic_config`.
By default (when no DTMF menu is configured), calls enter AI_CONVERSATION directly.
"""
from enum import Enum
from typing import Optional, Dict, Tuple


class IVRState(str, Enum):
    WELCOME = "WELCOME"
    LANGUAGE_SELECTION = "LANGUAGE_SELECTION"
    SERVICE_SELECTION = "SERVICE_SELECTION"
    AI_CONVERSATION = "AI_CONVERSATION"
    HUMAN_TRANSFER = "HUMAN_TRANSFER"
    ESCALATED = "ESCALATED"
    FEEDBACK = "FEEDBACK"
    CALL_END = "CALL_END"


SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "1": {"code": "en", "name": "English", "whisper_lang": "en"},
    "2": {"code": "hi", "name": "Hindi", "whisper_lang": "hi"},
    "3": {"code": "or", "name": "Odia", "whisper_lang": "or"},
}

# Intentionally empty: all service categories are generated dynamically from ingested guides/data.
SERVICE_CATEGORIES: Dict[str, Dict[str, str]] = {}
SERVICE_BY_KEY: Dict[str, Dict[str, str]] = {}

MAX_MENU_RETRIES = 3
MENU_TIMEOUT_SECONDS = 9.0


class IVRMenuStateMachine:
    """Dynamic call state machine.

    - In direct mode (default, or when no service categories exist): starts directly
      in `AI_CONVERSATION` with no static keypad IVR flow.
    - In menu mode (only when dynamic categories from ingested data are active and
      menu routing is explicitly enabled): supports dynamic DTMF navigation.
    """

    def __init__(
        self,
        service_categories: Optional[Dict[str, Dict[str, str]]] = None,
        *,
        direct_mode: bool = False,
    ):
        self._service_categories: Dict[str, Dict[str, str]] = (
            dict(service_categories) if service_categories else {}
        )
        self.direct_mode: bool = direct_mode
        self.state: IVRState = IVRState.WELCOME
        self.language: str = "en"
        self.service_key: Optional[str] = None
        self.service_info: Optional[Dict[str, str]] = None
        self.retries: int = 0

    def _default_service(self) -> Tuple[str, Dict[str, str]]:
        if self._service_categories:
            first = next(iter(self._service_categories.values()))
            return first.get("key", "general"), first
        return "general", {"key": "general", "label": "General Assistance"}

    def start_call(self) -> IVRState:
        """Start call with language selection (storyline), unless pure direct mode."""
        self.retries = 0
        if self.direct_mode:
            self.service_key, self.service_info = self._default_service()
            self.state = IVRState.AI_CONVERSATION
            return self.state
        self.state = IVRState.LANGUAGE_SELECTION
        return self.state

    def process_dtmf(self, digit: str) -> Tuple[IVRState, str]:
        """
        Processes a keypad DTMF digit according to current state.
        Returns (new_state, action_code):
          'LANGUAGE_SELECTED' | 'SERVICE_SELECTED' | 'HUMAN_TRANSFER' |
          'REPEAT_MENU' | 'INVALID_INPUT' | 'MAX_RETRIES_EXCEEDED' | 'IGNORED'
        """
        digit = digit.strip()

        if self.state == IVRState.LANGUAGE_SELECTION:
            if digit in SUPPORTED_LANGUAGES:
                self.language = SUPPORTED_LANGUAGES[digit]["code"]
                self.retries = 0
                # Always land on SERVICE_SELECTION so the capability prompt can play;
                # empty categories still accept free speech after session opens AI.
                self.state = IVRState.SERVICE_SELECTION
                return self.state, "LANGUAGE_SELECTED"

            # 0 on language menu → re-explain this menu (no earlier menu).
            if digit == "0":
                return self.state, "REPEAT_MENU"

            if digit == "9":
                self.state = IVRState.HUMAN_TRANSFER
                self.retries = 0
                return self.state, "HUMAN_TRANSFER"

            self.retries += 1
            if self.retries >= MAX_MENU_RETRIES:
                self.language = "en"
                self.retries = 0
                self.state = IVRState.SERVICE_SELECTION
                return self.state, "MAX_RETRIES_EXCEEDED"
            return self.state, "INVALID_INPUT"

        elif self.state == IVRState.SERVICE_SELECTION:
            if digit in self._service_categories:
                self.service_key = self._service_categories[digit]["key"]
                self.service_info = self._service_categories[digit]
                self.state = IVRState.AI_CONVERSATION
                self.retries = 0
                return self.state, "SERVICE_SELECTED"

            if digit == "9":
                self.state = IVRState.HUMAN_TRANSFER
                self.retries = 0
                return self.state, "HUMAN_TRANSFER"

            # 0 on the topic menu → previous (language) menu + re-explain.
            if digit == "0":
                self.state = IVRState.LANGUAGE_SELECTION
                self.retries = 0
                return self.state, "BACK_TO_LANGUAGE"

            self.retries += 1
            if self.retries >= MAX_MENU_RETRIES:
                self.service_key, self.service_info = self._default_service()
                self.state = IVRState.AI_CONVERSATION
                self.retries = 0
                return self.state, "MAX_RETRIES_EXCEEDED"
            return self.state, "INVALID_INPUT"

        elif self.state == IVRState.AI_CONVERSATION:
            # During AI: 0 → previous (service) menu + re-explain; 9 → human transfer.
            if digit == "0":
                if not self.direct_mode:
                    self.state = IVRState.SERVICE_SELECTION
                    self.service_key = None
                    self.service_info = None
                return self.state, "MAIN_MENU"
            if digit == "9":
                self.state = IVRState.HUMAN_TRANSFER
                return self.state, "HUMAN_TRANSFER"
            return self.state, "IGNORED"

        elif self.state == IVRState.FEEDBACK:
            # 0 → leave rating and return to previous (service) menu.
            if digit == "0":
                self.state = IVRState.SERVICE_SELECTION
                self.service_key = None
                self.service_info = None
                self.retries = 0
                return self.state, "MAIN_MENU"
            # Rating survey still allows instant agent transfer via 9.
            if digit == "9":
                self.state = IVRState.HUMAN_TRANSFER
                return self.state, "HUMAN_TRANSFER"
            return self.state, "IGNORED"

        return self.state, "IGNORED"

    def handle_timeout(self) -> Tuple[IVRState, str]:
        """Handles menu timeout when no keypad input was received."""
        self.retries += 1
        if self.retries >= MAX_MENU_RETRIES:
            if self.state == IVRState.LANGUAGE_SELECTION:
                self.language = "en"
                self.retries = 0
                self.state = IVRState.SERVICE_SELECTION
                return self.state, "MAX_RETRIES_EXCEEDED"
            elif self.state == IVRState.SERVICE_SELECTION:
                self.service_key, self.service_info = self._default_service()
                self.state = IVRState.AI_CONVERSATION
                self.retries = 0
                return self.state, "MAX_RETRIES_EXCEEDED"

        return self.state, "TIMEOUT_RETRY"

    def reset(self) -> None:
        """Resets state machine for new call."""
        self.state = IVRState.WELCOME
        self.language = "en"
        self.service_key = None
        self.service_info = None
        self.retries = 0
