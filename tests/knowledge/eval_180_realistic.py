import asyncio
import time
from services.conversation.response_generator import RAGFirstResponseGenerator
from storage.database import async_session

SINGLE_TURN_CASES = [
    ("Eligibility", "My annual income is 15.5 lakh. Am I eligible for any government scheme?"),
    ("Eligibility", "My family income is 2 lakh annually. Can my wife apply for Subhadra?"),
    ("Eligibility", "I earn 40,000 per month. Can I get an income certificate?"),
    ("Eligibility", "My father earns 6 lakh annually, but I am unemployed. Can I apply for an income certificate?"),
    ("Eligibility", "My wife is 35 years old and I work in a private company. Is she eligible for Subhadra?"),
    ("Eligibility", "My mother is 62 years old. Can she apply for Subhadra?"),
    ("Eligibility", "My wife is 25 and has no bank account. Can she apply for Subhadra?"),
    ("Eligibility", "I am receiving a government pension. Can my wife apply for Subhadra?"),
    ("Eligibility", "I pay income tax. Can a woman in my family receive Subhadra benefits?"),
    ("Eligibility", "I belong to the OBC category but my family income is high. Can I get a caste certificate?"),
    ("Eligibility", "I recently moved from Bihar to Odisha. Can I apply for an Odisha residence certificate?"),
    ("Subhadra", "What is the Subhadra Scheme?"),
    ("Subhadra", "Who can apply for the Subhadra Scheme?"),
    ("Subhadra", "What is the minimum and maximum age for Subhadra?"),
    ("Subhadra", "What is the maximum annual family income for Subhadra?"),
    ("Subhadra", "How much financial assistance does the Subhadra scheme provide?"),
    ("Subhadra", "Is an Aadhaar-linked bank account mandatory for Subhadra?"),
    ("Subhadra", "Where can I submit my Subhadra application?"),
    ("Income", "My father is a farmer and has no salary slip. How can he prove his income?"),
    ("Income", "Can I apply for an income certificate if I am unemployed?"),
    ("Income", "How long is an income certificate valid?"),
    ("Caste", "I belong to the SC category. How can I apply?"),
    ("Caste", "Can a General Category person obtain a caste certificate?"),
    ("Aadhaar", "I lost my Aadhaar card. How can I download another copy?"),
    ("Aadhaar", "Can Jana Seva enrol a newborn baby for Aadhaar?"),
    ("PAN", "I already have a PAN card but lost it. Can I apply again?"),
    ("PAN", "Can I hold two PAN cards?"),
    ("Bonafide", "I need a bonafide certificate for college admission. Where should I apply?"),
    ("Bonafide", "Can Jana Seva issue a bonafide certificate directly?"),
    ("Residence", "Can I apply for a residence certificate if I live in a rented house?"),
    ("Residence", "My Aadhaar address is from another state. Can I get an Odisha residence certificate?"),
    ("VoterID", "I just turned 18. How can I apply for a voter ID?"),
    ("VoterID", "What is Form 6?"),
    ("Legal", "I want to prepare an affidavit. What documents do I need?"),
    ("Legal", "What is the difference between registration and notarisation?"),
    ("Banking", "What banking services are available at Jana Seva?"),
    ("Banking", "What is the maximum cash withdrawal limit?"),
    ("Utilities", "Can you convert a JPG image into PDF?"),
    ("General", "Can I share my Aadhaar OTP with a service centre employee?"),
    ("General", "Who actually issues government certificates?"),
]

MULTI_TURN_CASES = [
    (156, ["My income is 15.5 lakh.", "Can I apply for any government scheme?"]),
    (157, ["I need a caste certificate.", "Will my family income affect eligibility?"]),
    (158, ["I need an income certificate.", "My father is a farmer.", "What proof should I provide?"]),
    (159, ["My wife wants Subhadra.", "I am a government employee.", "Will that affect her eligibility?"]),
    (160, ["I lost my Aadhaar.", "Can I apply for PAN without it?"]),
    (161, ["I need a bonafide certificate.", "Actually, my college is outside Odisha."]),
    (162, ["I want to prepare a rental agreement.", "Do both parties need to sign?"]),
    (163, ["I want a voter ID.", "I already have one in another district."]),
    (164, ["I need a residence certificate.", "I live in a rented apartment.", "I don't have land documents."]),
    (165, ["Can I get an income certificate?", "My salary is 80,000.", "Will I qualify for a scholarship?"]),
    (166, ["I want to update Aadhaar.", "My mobile number is lost.", "Can I do it online?"]),
    (167, ["Can I get a duplicate PAN?", "I don't remember my PAN number."]),
    (168, ["I want to create a will.", "Can Jana Seva register it?"]),
    (169, ["Can I withdraw money using Aadhaar?", "What is the transaction limit?"]),
    (170, ["I want to convert my documents into PDF.", "Can you resize my photograph too?"]),
]

async def main():
    gen = RAGFirstResponseGenerator()
    ok = 0
    t0 = time.perf_counter()
    for cid, turns in MULTI_TURN_CASES:
        hist = []
        for q in turns:
            resp = await gen.generate_response(
                q, hist, "879e9bda-8049-4824-9aa0-fc5e9f0012d9", "en", None,
                session_factory=async_session, call_uuid=f"eval-mt-{cid}"
            )
            hist.append({"role": "user", "content": q})
            hist.append({"role": "assistant", "content": resp.text})
        if len((resp.text or "").strip()) >= 20:
            ok += 1
        print(f"[MT-{cid}] Last Q: {turns[-1]}\n  -> ({resp.source}, grounded={resp.grounded}, {resp.latency_ms}ms) {resp.text[:140]}\n")
    dt = time.perf_counter() - t0
    print(f"Multi-turn Summary: {ok}/{len(MULTI_TURN_CASES)} answered in {dt:.2f}s")

if __name__ == "__main__":
    asyncio.run(main())
