"""Seed multilingual prototype examples for Odisha Jana Seva domain classification."""

from __future__ import annotations

from typing import Dict, List

from services.voice.orchestration.domain_decision import DomainDecision

DEFAULT_DOMAIN_EXAMPLES: Dict[DomainDecision, List[str]] = {
    DomainDecision.IN_DOMAIN: [
        # English
        "Who is eligible for Subhadra Yojana in Odisha?",
        "What documents are needed for caste certificate?",
        "How do I apply for a residence certificate in eDistrict Odisha?",
        "How can I get an income certificate for my family?",
        "Where do I apply for a bonafide certificate?",
        "Can Jana Seva help with Voter ID EPIC registration?",
        "How to update Aadhaar card or apply for PAN card?",
        # Hindi / Romanized
        "सुभद्रा योजना के लिए कौन पात्र है?",
        "जाति प्रमाण पत्र के लिए क्या दस्तावेज़ चाहिए?",
        "आय प्रमाण पत्र कैसे बनेगा?",
        "निवास प्रमाण पत्र के लिए आवेदन कैसे करें?",
        "subhadra yojana eligibility kya hai",
        "caste certificate documents chahiye",
        # Odia
        "ସୁଭଦ୍ରା ଯୋଜନା ପାଇଁ କିଏ ଯୋଗ୍ୟ?",
        "ଜାତି ପ୍ରମାଣପତ୍ର ପାଇଁ କେଉଁ ଡକୁମେଣ୍ଟ ଦରକାର?",
        "ବାସସ୍ଥାନ ପ୍ରମାଣପତ୍ର କିପରି ଆବେଦନ କରିବେ?",
    ],
    DomainDecision.OUT_OF_DOMAIN: [
        # English
        "Order biryani from Swiggy or cancel my Zomato order",
        "What time does the train leave Bhubaneswar railway station?",
        "How do I book a flight ticket from the airport?",
        "What is the weather in Mumbai today?",
        "Who won the cricket match yesterday?",
        "What is the price of petrol or diesel today?",
        "Write a python script to sort a list",
        "Book a movie ticket for tonight",
        "How to make tea at home?",
        # Hindi / Odia
        "स्विगी से खाना कैसे ऑर्डर करें?",
        "ट्रेन कितने बजे स्टेशन से छूटेगी?",
        "एयरपोर्ट से फ्लाइट टिकट कैसे बुक करें?",
        "आज का मौसम कैसा है?",
        "मुझे एक अच्छा जोक सुनाओ",
        "ଭୁବନେଶ୍ୱର ରେଳ ଷ୍ଟେସନରୁ ଟ୍ରେନ୍ କେତେବେଳେ ଛାଡ଼ିବ?",
        "ଆଜିର ପାଗ କେମିତି ଅଛି?",
    ],
    DomainDecision.AMBIGUOUS: [
        "Tell me about my certificate",
        "What documents do I need?",
        "How much does it cost?",
        "Can you help me apply?",
        "सर्टिफिकेट के बारे में बताइए",
        "कागजात क्या लगेंगे?",
    ],
    DomainDecision.IN_DOMAIN_UNSUPPORTED: [
        "What is the exact live status of my application number?",
        "Check my personal bank balance right now",
        "When exactly will my Subhadra money be credited to my account?",
        "मेरा एप्लीकेशन नंबर का स्टेटस क्या है?",
    ],
}
