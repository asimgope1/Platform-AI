import pytest
from telephony.speech_normalizer import normalize_for_speech


@pytest.mark.parametrize(
    "text, language",
    [
        ("Your complaint ID is JS10245", "en"),
        ("Your mobile number is 9876543210", "en"),
        ("Your balance is ₹5,000", "en"),
        ("आपका OTP 123456 है", "hi"),
        ("ଆପଣଙ୍କ OTP 123456 ଅଟେ", "or"),
        ("Your PAN application is pending", "en"),
    ],
)
def test_normalization_does_not_return_empty(text, language):
    result = normalize_for_speech(text, language)
    assert isinstance(result, str)
    assert result.strip()


def test_exact_normalizations():
    assert normalize_for_speech("Your complaint ID is JS10245", "en") == "Your complaint I D is J S 1 0 2 4 5"
    assert normalize_for_speech("Your mobile number is 9876543210", "en") == "Your mobile number is 9 8 7 6 5, 4 3 2 1 0"
    assert normalize_for_speech("Your balance is ₹5,000", "en") == "Your balance is 5000 rupees"
    assert normalize_for_speech("Your PAN application is pending", "en") == "Your P A N application is pending"
    assert normalize_for_speech("ଆପଣଙ୍କ OTP 123456 ଅଟେ", "or") == "ଆପଣଙ୍କ ଓ ଟି ପି 123456 ଅଟେ"
    assert normalize_for_speech("आपका OTP 123456 है", "hi") == "आपका ओ टी पी 123456 है"
