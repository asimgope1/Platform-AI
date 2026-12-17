#!/usr/bin/env python3
"""Benchmark SLMMiniIVRModel across English, Hindi, Odia, Hinglish, and Out-of-Domain queries."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from services.knowledge.slm_mini_ivr_model import SLMMiniIVRModel, understand_utterance

TESTS = {
    "en": [
        "What is Subhadra Yojana?",
        "Who is eligible for Subhadra Yojana?",
        "What documents are required for income certificate?",
        "How long does caste certificate take?",
        "Where do I apply for residence certificate?",
        "How to get PAN card?",
        "How to update Aadhaar?",
        "Why is bonafide certificate needed?",
    ],
    "hi": [
        "सुभद्रा योजना क्या है?",
        "सुभद्रा योजना के लिए पात्रता क्या है?",
        "आय प्रमाण पत्र के लिए कौन से दस्तावेज चाहिए?",
        "जाति प्रमाण पत्र बनने में कितना समय लगता है?",
        "निवास प्रमाण पत्र कहां से बनवाएं?",
        "पैन कार्ड कैसे बनवाएं?",
        "आधार कार्ड अपडेट कैसे करें?",
        "बोनाफाइड सर्टिफिकेट क्यों चाहिए?",
    ],
    "or": [
        "ସୁଭଦ୍ରା ଯୋଜନା କଣ?",
        "ସୁଭଦ୍ରା ଯୋଜନା ପାଇଁ ଯୋଗ୍ୟତା କଣ?",
        "ଆୟ ପ୍ରମାଣପତ୍ର ପାଇଁ କଣ କାଗଜପତ୍ର ଦରକାର?",
        "ଜାତି ପ୍ରମାଣପତ୍ର କେତେ ଦିନରେ ମିଳେ?",
        "ବାସସ୍ଥାନ ପ୍ରମାଣପତ୍ର କେଉଁଠାରୁ କରିବି?",
        "ପାନ୍ କାର୍ଡ କିପରି କରିବି?",
        "ଆଧାର କାର୍ଡ ଅପଡେଟ୍ କେମିତି କରିବି?",
        "ବୋନାଫାଇଡ୍ ସାର୍ଟିଫିକେଟ୍ କାହିଁକି ଦରକାର?",
    ],
    "mix": [
        "Bhaiya Subhadra yojana ka paisa kab aayega?",
        "Mera caste certificate apply kiye 15 din ho gaya, status kaise check karu?",
        "Newborn baby ka Aadhaar card banwana hai, kitna paisa lagega?",
        "Sir bonafide certificate school se milega ya jana seva kendra se?",
    ],
    "ood": [
        "Who won the cricket world cup in 2011?",
        "What is the weather in Tokyo today?",
        "Tell me a joke about robots.",
    ],
}


def main() -> None:
    slm = SLMMiniIVRModel(Path("data/slm_mini_ivr_model.json"))
    slm.answer_meta("What is Subhadra Yojana?", language="en")  # warmup

    total_in, total_hits = 0, 0
    for lang, queries in TESTS.items():
        hits = 0
        confs = []
        t0 = time.perf_counter()
        for q in queries:
            res = slm.answer_meta(q, language=lang if lang in ("en", "hi", "or") else "hi")
            u = understand_utterance(q, language=lang if lang in ("en", "hi", "or") else "hi")
            if hasattr(res, "text") and res.text:
                hits += 1
                confs.append(float(getattr(res, "confidence", 0.0) or 0.0))
            elif isinstance(res, dict) and res.get("answer"):
                hits += 1
                confs.append(float(res.get("confidence") or 0.0))
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
        if lang == "ood":
            print(f"[{lang.upper()}] False positives: {hits}/{len(queries)} | {dt_ms}ms")
        else:
            total_in += len(queries)
            total_hits += hits
            print(f"[{lang.upper()}] Hit rate: {hits}/{len(queries)} | avg_conf={avg_conf} | {dt_ms}ms ({round(dt_ms/len(queries), 1)}ms/q)")

    print(f"\nOverall in-domain hit rate: {total_hits}/{total_in} ({round(100*total_hits/total_in, 1)}%)")


if __name__ == "__main__":
    main()
