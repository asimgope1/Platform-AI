"""Multilingual (English, Hindi, Odia, Hinglish, Odia-English) & Whisper typo tests."""

import pytest
from providers.chat.ivr_mini_model import ivr_mini_brain


@pytest.mark.parametrize(
    "query,lang,expected_terms",
    [
        ("सुभद्रा योजना के बारे में बताइए", "hi", ["सुभद्रा"]),
        ("मूजे, अप, सु बदद्र योदना के बारे में बताती", "hi", ["सुभद्रा"]),
        ("जाति प्रमाण पत्र कैसे बनेगा?", "hi", ["जाति"]),
        ("ଆୟ ପ୍ରମାଣପତ୍ର କେମିତି କରିବି?", "or", ["ଆୟ"]),
        ("ଏହି ସାର୍ଟିଫିକେଟ୍ କେମିତି କରିବି?", "or", ["ଜନ ସେବା", "ସେବା", "ପ୍ରମାଣପତ୍ର", "ପ୍ରତିନିଧି"]),
        ("Kitna paisa lagega?", "hi", ["शुल्क", "रुपये", "फीस", "जानकारी", "एजेंट"]),
        ("Iska application kaise karna hai?", "hi", ["आवेदन", "जन सेवा", "प्रमाण", "एजेंट"]),
        ("Kahan se banega?", "hi", ["जन सेवा", "केंद्र", "एजेंट"]),
        ("Kaun kaun se documents lagenge?", "hi", ["दस्तावेज", "आधार", "एजेंट"]),
        ("Where can I apply for cost certificate?", "en", ["caste"]),
        ("How can I apply for Aadhhar card?", "en", ["aadhaar"]),
    ],
)
def test_multilingual_and_whisper_variants(query: str, lang: str, expected_terms: list[str]) -> None:
    """Verify Hindi, Odia, Hinglish, and Whisper-distorted queries."""
    reply = ivr_mini_brain.synthesize(query, language=lang).lower()
    assert any(term.lower() in reply for term in expected_terms), (
        f"Query '{query}' ({lang}) returned unexpected reply: {reply}"
    )
