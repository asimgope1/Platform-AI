#!/usr/bin/env python3
"""Expand Jana Seva spoken catalog with WH question permutations.

Generates why/what/where/when/how/who/how-much/how-long variants with
intent-specific guide-faithful answers (how/process vs where/location are separate).
Writes data/jana_seva_spoken_catalog.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "jana_seva_spoken_catalog.json"
STRUCTURED_KB = ROOT / "data" / "jana_seva_structured_kb.json"


def _load_structured_kb() -> dict:
    if not STRUCTURED_KB.exists():
        return {}
    try:
        return json.loads(STRUCTURED_KB.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _kb_answers(kb: dict, topic_key: str) -> dict[str, str]:
    topic = (kb.get("topics") or {}).get(topic_key) or {}
    answers = topic.get("answers") or {}
    return {str(k): str(v) for k, v in answers.items() if isinstance(v, str) and v.strip()}


def _kb_curated_qas(kb: dict, topic_key: str) -> list[dict]:
    topic = (kb.get("topics") or {}).get(topic_key) or {}
    return [dict(item) for item in (topic.get("curated_qas") or []) if isinstance(item, dict)]


def _apply_kb_to_services(services: list[dict], kb: dict) -> list[dict]:
    """Overlay speakable answers from structured KB onto SERVICES (source of truth)."""
    out: list[dict] = []
    for svc in services:
        merged = dict(svc)
        answers = dict(svc.get("answers") or {})
        kb_ans = _kb_answers(kb, svc["key"])
        answers.update(kb_ans)
        merged["answers"] = answers
        out.append(merged)
    return out

# Intent → question stem templates. {name} = service display name.
# Keep answers guide-faithful; never invent fees/dates.
WH_TEMPLATES = {
    "definition": [
        "What is {name}?",
        "What is a {name}?",
        "What is an {name}?",
        "Tell me about {name}",
        "Tell me about the {name}",
        "Explain {name}",
        "Explain the {name}",
        "Can you explain {name}?",
        "Could you explain {name}?",
        "Please explain {name}",
        "What does {name} mean?",
        "Meaning of {name}",
        "Describe {name}",
        "I want to know about {name}",
        "I need information on {name}",
        "Information about {name}",
        "Please tell me what {name} is",
        "Give me details of {name}",
        "Give information on {name}",
        "Details of {name}",
        "Brief about {name}",
        "Say something about {name}",
        "Do you know about {name}?",
        "What do you mean by {name}?",
        "I have a question about {name}",
        "Help me with {name}",
        "About {name}",
        "{name} details",
        "{name} kya hai",
        "{name} ke bare me batao",
        "Mujhe {name} ke bare me batao",
        "{name} kya hota hai",
        "{name} ke baare mein bataiye",
        "{name} bisaya re kuhantu",
    ],
    "purpose": [
        "Why is {name} needed?",
        "Why do I need {name}?",
        "Why should I take {name}?",
        "Why get {name}?",
        "What is {name} used for?",
        "What is the purpose of {name}?",
        "What is {name} for?",
        "Where is {name} required?",
        "Where do I need {name}?",
        "Where is {name} useful?",
        "When is {name} required?",
        "When do I need {name}?",
        "When should I apply for {name}?",
        "{name} required for what?",
        "Is {name} compulsory?",
        "Is {name} mandatory?",
        "Do I need {name}?",
        "Why is {name} important?",
        "{name} kis liye chahiye",
        "{name} kyu chahiye",
    ],
    "eligibility": [
        "Who can apply for {name}?",
        "Who can get {name}?",
        "Who is eligible for {name}?",
        "Who may apply for {name}?",
        "Who is eligible to get {name}?",
        "What is the eligibility for {name}?",
        "What are the eligibility criteria for {name}?",
        "Eligibility for {name}",
        "Eligibility criteria of {name}",
        "Am I eligible for {name}?",
        "Who qualifies for {name}?",
        "Can I apply for {name}?",
        "Can anybody apply for {name}?",
        "Can unmarried women apply for {name}?",
        "Is there an age limit for {name}?",
        "What is the age limit for {name}?",
        "What are the conditions for {name}?",
        "Requirements to get {name}",
        "Who is allowed to take {name}?",
        "{name} ke liye kaun eligible hai",
        "{name} eligibility kya hai",
    ],
    "amount": [
        "How much money is given in {name}?",
        "How much benefit in {name}?",
        "How much is given under {name}?",
        "What is the amount for {name}?",
        "What is the benefit amount for {name}?",
        "How much rupees in {name}?",
        "How much payment in {name}?",
        "{name} me kitna milta hai",
        "{name} benefit kitna hai",
    ],
    "documents": [
        "What documents are needed for {name}?",
        "What documents do I need for {name}?",
        "Which documents are required for {name}?",
        "What papers are needed for {name}?",
        "What papers do I need for {name}?",
        "What is the document checklist for {name}?",
        "Documents required for {name}",
        "Document list for {name}",
        "What do I need to submit for {name}?",
        "Which papers for {name}?",
        "Checklist for {name}",
        "What proofs are needed for {name}?",
        "Which proofs for {name}?",
        "What all documents for {name}?",
        "Required documents for {name}",
        "Papers needed for {name}",
        "What should I carry for {name}?",
        "What do I bring for {name}?",
        "Docs needed for {name}",
        "Docs for {name}",
        "Doc needed for {name}",
        "What document needed for {name}",
        "What docs needed for {name}",
        "Documents needed for {name}",
        "{name} ke liye kaun se documents",
        "{name} documents kya lagega",
    ],
    "apply": [
        "How do I apply for {name}?",
        "How to apply for {name}?",
        "How can I apply for {name}?",
        "How should I apply for {name}?",
        "What is the process for {name}?",
        "What is the procedure for {name}?",
        "What are the steps to apply for {name}?",
        "Steps for {name}",
        "How to get {name}?",
        "How can I get {name}?",
        "How do I get {name}?",
        "Application process for {name}",
        "How to submit application for {name}?",
        "How to make {name}?",
        "I want to apply for {name}",
        "Please help me apply for {name}",
        "Online apply for {name}",
        "{name} kaise apply kare",
        "{name} kaise milega",
    ],
    "location": [
        "Where do I apply for {name}?",
        "Where can I apply for {name}?",
        "Where to apply for {name}?",
        "Where to get {name}?",
        "Where should I apply for {name}?",
        "Where can I get {name}?",
        "Where do I submit {name}?",
        "Where can I submit {name}?",
        "Where is {name} applied?",
        "From where can I apply for {name}?",
        "Which centre for {name}?",
        "Which office for {name}?",
        "{name} kahan se milega",
        "{name} kahan apply kare",
        "{name} kahan se apply kare",
    ],
    "timing": [
        "When is {name} released?",
        "When will {name} be released?",
        "When do I get {name}?",
        "When will I get {name}?",
        "When is the benefit for {name} paid?",
        "When is payment for {name}?",
        "When does {name} money come?",
        "When is instalment for {name}?",
        "Release date of {name}",
        "{name} kab milega",
        "{name} kab release hoga",
    ],
    "fee": [
        "How much is the fee for {name}?",
        "How much fees for {name}?",
        "How much fee for {name}?",
        "What is the fee for {name}?",
        "What is the cost of {name}?",
        "What are the charges for {name}?",
        "How much does {name} cost?",
        "Is there a fee for {name}?",
        "What is the exact fee for {name}?",
        "Price of {name}",
        "Fees for {name}",
        "Cost of {name}",
        "Charges for {name}",
        "Kitna fees for {name}",
        "{name} ka fee kitna hai",
        "{name} kitne ka hai",
        "Government fee for {name}",
    ],
    "processing": [
        "How long does {name} take?",
        "How long will {name} take?",
        "What is the processing time for {name}?",
        "How many days for {name}?",
        "How many days does {name} take?",
        "When will {name} be ready?",
        "What is the timeline for {name}?",
        "Processing time for {name}",
        "How long for {name}?",
        "How long to get {name}?",
        "How soon can I get {name}?",
        "Tat for {name}",
        "Time taken for {name}",
        "{name} kitne din me milega",
        "{name} kab tak milega",
    ],
    "status": [
        "How to check {name} status?",
        "How can I check {name} status?",
        "Track my {name} application",
        "What is the status of my {name}?",
        "Check {name} application status",
        "How do I check {name} application status?",
        "{name} status kaise check kare",
    ],
}

FEE_ANSWER = (
    "I don't have the exact fee amount with me right now. "
    "Please check with the office or official portal, and keep the government fee separate from any service charge. "
    "If you'd like, I can transfer you to an agent — just say yes, or press 9."
)
PROCESSING_ANSWER = (
    "I don't have a fixed timeline for that. "
    "The office will confirm how long it takes, so please keep your acknowledgement number handy to track it. "
    "If you'd like, I can transfer you to an agent — just say yes, or press 9."
)

# Extra WH stems for denser coverage (still intent-tagged).
EXTRA_WH_TEMPLATES: dict[str, list[str]] = {
    "eligibility": [
        "What is the age limit for {name}?",
        "Is eighteen year old eligible for {name}?",
        "Is 18 years enough for {name}?",
        "Do I need NFSA for {name}?",
        "Do I need ration card for {name}?",
        "Who is not eligible for {name}?",
        "What are the ineligibility rules for {name}?",
        "Can government employees get {name}?",
        "Can ASHA worker apply for {name}?",
    ],
    "amount": [
        "How much per year in {name}?",
        "Is {name} fifty thousand total?",
        "How many instalments in {name}?",
        "Is {name} ten thousand per year?",
        "How is {name} money paid?",
        "{name} kitna milta hai",
        "{name} me kitna paisa milta hai",
    ],
    "timing": [
        "When are {name} instalments released?",
        "When is Rakhi instalment of {name}?",
        "When is Women's Day instalment of {name}?",
        "When does {name} payment come?",
    ],
    "apply": [
        "How to apply online for {name}?",
        "Can I apply for {name} on eDistrict?",
        "What is the official website for {name}?",
        "What is the helpline for {name}?",
        "{name} helpline number",
        "{name} portal",
    ],
    "fee": [
        "Is there government fee for {name}?",
        "Is {name} free on eDistrict?",
        "Any service charge for {name}?",
    ],
    "processing": [
        "Is {name} ten working days?",
        "ORTPS time for {name}",
        "How many working days for {name}?",
    ],
    "definition": [
        "Is {name} for pregnant women?",
        "Is {name} a maternity scheme?",
        "Is {name} only for pregnant ladies?",
    ],
}

# Human, phone-natural answers (guide + official portals; no invented centre fees).
# Overlay from data/jana_seva_structured_kb.json happens in build_catalog().
SERVICES = [
    {
        "key": "subhadra",
        "names": ["Subhadra Scheme", "Subhadra", "Subhadra Yojana", "Subhadra benefit"],
        "section": "2. Subhadra Scheme",
        "answers": {
            "definition": (
                "Sure — Subhadra is Odisha's flagship scheme for women's financial support. "
                "Eligible women can get up to fifty thousand rupees over five years — ten thousand a year — "
                "but only if they meet the rules every year. It is not a maternity or pregnant-women scheme."
            ),
            "eligibility": (
                "In simple terms: you should be a woman resident of Odisha, age twenty-one or more and below sixty "
                "on the cut-off date, with Aadhaar date of birth used for age. You should be on an N F S A or S F S S "
                "ration card, or if not, family income should not be more than two lakh fifty thousand rupees a year. "
                "Rules and ineligibility lists can change, so please confirm on subhadra.odisha.gov.in or helpline "
                "one four six seven eight."
            ),
            "documents": (
                "You'll usually need Aadhaar, a bank account in your name that is Aadhaar and D B T enabled, "
                "and ration-card or income proofs as asked. Income and residence certificates are often useful. "
                "Please confirm the latest checklist on the official Subhadra portal."
            ),
            "apply": (
                "Apply through the official Subhadra portal subhadra.odisha.gov.in, or get help at a Jana Seva "
                "Kendra or C S C with your documents. Money is released only after verification and approval, "
                "into your Aadhaar-enabled bank account."
            ),
            "location": (
                "Apply online at subhadra.odisha.gov.in, or take help at a Jana Seva Kendra / C S C. "
                "The official Subhadra helpline is one four six seven eight."
            ),
            "timing": (
                "The yearly ten thousand rupees is usually paid in two instalments of five thousand — often around "
                "Rakhi Purnima and International Women's Day on eighth March. Exact release depends on approval "
                "and the official schedule, so check the Subhadra portal."
            ),
            "purpose": (
                "It is meant to financially empower women in Odisha with direct benefit support, digital inclusion, "
                "and a Subhadra card — not a pregnancy-only scheme."
            ),
            "amount": (
                "Eligible women can receive up to fifty thousand rupees over five years — that is ten thousand "
                "rupees a year, usually in two instalments of five thousand. Payment goes by D B T to your "
                "Aadhaar-enabled bank account. Please confirm current rules on the official Subhadra portal."
            ),
            "fee": (
                "I don't quote a centre service charge here. Use the official Subhadra portal or helpline "
                "one four six seven eight for scheme rules, and ask at the counter if any local service charge "
                "applies for assistance."
            ),
            "processing": (
                "There isn't a single fixed private timeline I can promise. After approval, yearly benefit is "
                "released as per the official instalment schedule. Keep your application or acknowledgement "
                "details, and track on subhadra.odisha.gov.in or helpline one four six seven eight."
            ),
        },
        "extra_keywords": [
            "subhadra", "yojana", "scheme", "benefit", "instalment", "rakhi", "nfsa", "sfss", "14678",
        ],
    },
    {
        "key": "legal",
        "names": ["legal documents", "legal document services", "affidavit services", "affidavit", "power of attorney"],
        "section": "3. Legal Documents",
        "answers": {
            "definition": (
                "Jana Seva helps with legal documents such as affidavits, agreements, powers of attorney, "
                "wills, and notarisation paperwork. Tell us which legal paper you need."
            ),
            "eligibility": (
                "Anyone who needs an affidavit, agreement, power of attorney, will draft, or notarisation "
                "help can use Jana Seva legal document support. Bring identity and the facts of the paper you need."
            ),
            "documents": (
                "For legal documents at Jana Seva, bring identity proof (usually Aadhaar), address proof, and "
                "any papers that support the affidavit or agreement facts. The centre will confirm the checklist "
                "for your specific legal paper."
            ),
            "apply": (
                "Just tell us which paper you need. The centre helps prepare it, and then you complete it "
                "before the concerned office so it becomes legally valid."
            ),
            "location": (
                "Come to a Jana Seva Kendra — the centre helps prepare the paper, then you complete it "
                "before the concerned office."
            ),
            "purpose": (
                "People come for affidavits, agreements, powers of attorney, wills, and notarisation help."
            ),
            "fee": (
                "I don't have the exact fee for legal documents, affidavits, or notarisation with me right now. "
                "Stamp paper and notary charges vary — please check with the Jana Seva centre or the concerned office."
            ),
            "processing": (
                "There is no single fixed timeline for legal documents — drafting an affidavit or agreement is often "
                "same-day at the centre, but notarisation or registration depends on the office."
            ),
            "status": (
                "Legal document drafting at Jana Seva is usually completed when you visit — ask the same centre "
                "for your draft status. If notarisation or registration was filed, use that office's acknowledgment."
            ),
        },
        "extra_keywords": ["legal", "affidavit", "will", "notar", "heir", "agreement"],
    },
    {
        "key": "caste",
        "names": [
            "caste certificate",
            "caste",
            "caste cert",
            "SC certificate",
            "ST certificate",
            "OBC certificate",
            "SEBC certificate",
            "scheduled caste certificate",
            "scheduled tribe certificate",
        ],
        "section": "4. Caste Certificate",
        "answers": {
            "definition": (
                "A caste certificate is the paper that shows your caste identity — schools, jobs, and "
                "schemes often ask for it. Categories can be S C, S T, O B C or S E B C, but the revenue "
                "office decides only after checking your records."
            ),
            "eligibility": (
                "The revenue office looks at your caste identity and supporting papers, then decides. "
                "It may fall under S C, S T, O B C or S E B C, depending on your case and Presidential "
                "Orders for Odisha."
            ),
            "documents": (
                "Most people bring Aadhaar, residence proof, father’s or sibling’s caste certificate if available, "
                "birth or school records, R O R or land pass book, a photo, and signature. eDistrict also accepts "
                "voter I D, P A N, or self-declaration as relevant."
            ),
            "apply": (
                "Register once on edistrict.odisha.gov.in, apply for the right caste certificate, upload proofs, "
                "and track status — or take help at a Jana Seva Kendra / C S C."
            ),
            "location": (
                "Come to a Jana Seva Kendra or use eDistrict Odisha online; the revenue office then "
                "verifies and issues the certificate."
            ),
            "purpose": (
                "You'll need it when education, a job, or a government scheme asks you to prove your caste."
            ),
            "fee": (
                "On the official eDistrict Odisha portal there is no government service charge for the listed "
                "caste certificate services. A centre may still collect a separate service charge for assistance."
            ),
            "processing": (
                "Official eDistrict Odisha O R T P S timeline for O B C caste certificate is about fifteen "
                "working days; other caste categories follow the portal timeline. Keep your acknowledgement "
                "to track status."
            ),
        },
        "extra_keywords": ["caste", "community", "sc", "st", "obc", "edistrict"],
    },
    {
        "key": "income",
        "names": ["income certificate", "income", "income cert"],
        "section": "5. Income Certificate",
        "answers": {
            "definition": (
                "An income certificate is the official paper that shows how much you or your family earn. "
                "On eDistrict Odisha, income of all members living in a common mess from salary, business, "
                "agriculture, and other sources for the previous financial year is considered."
            ),
            "eligibility": (
                "You'll need to show who you are, where you live, and income proofs for the family as the "
                "office asks. They decide the final figure after verification."
            ),
            "documents": (
                "Usually Aadhaar, residence proof, and income proofs such as salary certificate, I T R, "
                "R O R, or other income documents, plus photo and signature."
            ),
            "apply": (
                "Apply on edistrict.odisha.gov.in or with help at a Jana Seva Kendra / C S C. Submit identity, "
                "residence, and income proofs, then track with your acknowledgement."
            ),
            "location": (
                "Apply online on eDistrict Odisha, or at a Jana Seva Kendra / Tahasil with your proofs."
            ),
            "purpose": (
                "It's mainly for schemes, scholarships, or benefits that need official proof of your income."
            ),
            "fee": (
                "On the official eDistrict Odisha portal there is no government service charge for income "
                "certificate. Ask at the centre about any separate service charge for assistance."
            ),
            "processing": (
                "Official eDistrict Odisha O R T P S timeline for income certificate is about ten working days. "
                "Keep your acknowledgement to track it."
            ),
        },
        "extra_keywords": ["income", "edistrict", "ortps"],
    },
    {
        "key": "aadhaar",
        "names": ["Aadhaar", "Aadhaar card", "Aadhaar services", "Aadhar", "Aadhar card"],
        "section": "6. Aadhaar Card Services",
        "answers": {
            "definition": (
                "We can help with Aadhaar enrolment, updates, and download. "
                "Please use only an authorised Aadhaar centre and follow the current U I D A I process."
            ),
            "apply": (
                "First decide whether you need a new enrolment, a name or address update, a biometric update, "
                "or just a download. Book an appointment if needed on the U I D A I appointment site, go to an "
                "authorised centre, complete verification, and keep your acknowledgement slip."
            ),
            "location": (
                "Go to an authorised Aadhaar centre or Aadhaar Seva Kendra, or use the official U I D A I "
                "myAadhaar channel. A Jana Seva Kendra can also guide you to the right place. "
                "U I D A I helpline is one nine four seven."
            ),
            "eligibility": (
                "Aadhaar enrolment is generally for eligible residents of India, and the process differs "
                "for adults and children. Updates follow U I D A I rules, and biometric or some updates "
                "need you to be present at an authorised centre."
            ),
            "documents": (
                "Carry your identity and address proofs — whatever the authorised Aadhaar centre or "
                "U I D A I channel asks for enrolment or update."
            ),
            "purpose": (
                "It's for getting a new Aadhaar, updating your details, or downloading your Aadhaar safely."
            ),
            "fee": (
                "As per U I D A I: new enrolment is free. Demographic update done separately is usually "
                "seventy-five rupees. Biometric update is usually one hundred twenty-five rupees, with free "
                "rules for many child updates. A local centre may also have facilitation charges — please "
                "confirm at the counter."
            ),
            "processing": (
                "Download can be quick online after Aadhaar is generated. Enrolment and updates depend on "
                "centre verification and U I D A I processing — keep your acknowledgement and track status "
                "on the official U I D A I portal or helpline one nine four seven."
            ),
        },
        "extra_keywords": ["aadhaar", "aadhar", "uidai", "update", "enrol", "1947"],
    },
    {
        "key": "pan",
        "names": ["PAN card", "PAN", "PAN card services", "permanent account number"],
        "section": "7. PAN Card Services",
        "answers": {
            "definition": (
                "Yes — we can help with a new PAN, a correction, or a reprint. "
                "One important thing: never apply for a second PAN if you already have one — "
                "having more than one can attract a heavy penalty."
            ),
            "apply": (
                "Tell us if it's a new PAN, a correction, or a reprint. Then submit the current form and proofs "
                "through an authorised PAN channel such as U T I I T S L or the official Income Tax channel, "
                "finish authentication, and track with your acknowledgement."
            ),
            "location": (
                "You can apply at a Jana Seva Kendra or through an authorised PAN centre / official "
                "Income Tax PAN channel."
            ),
            "documents": (
                "You'll need proof of identity, address, and date of birth. "
                "For correction or reprint, please bring your existing PAN details."
            ),
            "purpose": (
                "People come for a new PAN, to fix details, or to get a reprint — and you should keep only one PAN."
            ),
            "eligibility": (
                "Anyone who needs a PAN under Income Tax rules can apply. "
                "If you're correcting or reprinting, use your existing PAN — don't take a second one."
            ),
            "fee": (
                "PAN fees are set by the authorised agency and can change. Please check the official P A N "
                "portal or ask at the counter, and keep government or agency fee separate from any local "
                "service charge."
            ),
            "processing": (
                "After you submit through an authorised channel, track with your acknowledgement. "
                "Timelines vary — the agency portal shows the current status."
            ),
        },
        "extra_keywords": ["pan", "correction", "duplicate", "reprint", "272B"],
    },
    {
        "key": "bonafide",
        "names": ["bonafide certificate", "bonafide", "bona fide certificate", "bona fide"],
        "section": "8. Bonafide Certificate",
        "answers": {
            "definition": (
                "A bonafide certificate simply confirms that you belong to a school, college, or workplace. "
                "That institution decides who gets it — there isn't one rule for the whole state."
            ),
            "purpose": (
                "Schools, colleges, or employers ask for it to confirm you're a student, staff, or member. "
                "Ask them which format they want."
            ),
            "eligibility": (
                "Usually you should be a current or former student, employee, resident, or member "
                "of the place that's issuing the certificate."
            ),
            "documents": (
                "Most places ask for a request letter saying why you need it, your identity proof, "
                "and your I D or enrolment or employment record. Follow whatever else they ask."
            ),
            "apply": (
                "Ask your school, college, or office what format they accept, then give them a request letter "
                "with your purpose and identity proofs. Only they can issue it."
            ),
            "location": (
                "Apply at your school, college, or workplace — only they can issue a bonafide certificate."
            ),
            "fee": FEE_ANSWER,
            "processing": PROCESSING_ANSWER,
        },
        "extra_keywords": ["bonafide"],
    },
    {
        "key": "residence",
        "names": [
            "residence certificate",
            "residential certificate",
            "domicile certificate",
            "resident certificate",
            "residence",
            "nativity certificate",
        ],
        "section": "9. Residence Certificate",
        "answers": {
            "definition": (
                "A residence or resident certificate shows that you live in a locality in Odisha. "
                "On eDistrict Odisha, it is generally for people who have lived continuously for at least "
                "one year in that Tahasil — with limited relaxations for transferred government employees "
                "and newly married women."
            ),
            "documents": (
                "Bring any accepted residence proofs such as Aadhaar or voter I D, ration card, electricity "
                "or water bill, R O R or land records, bank passbook first page, lease agreement, or similar "
                "— plus photo and signature as asked."
            ),
            "apply": (
                "You can apply on edistrict.odisha.gov.in after one-time registration, or take help at a "
                "C S C / Jana Seva Kendra. Submit the form with proofs and track with your acknowledgement."
            ),
            "location": (
                "Apply online on eDistrict Odisha, or at a Jana Seva Kendra / C S C / Tahasil with your "
                "identity and residence proofs."
            ),
            "eligibility": (
                "Usually you should have lived continuously for at least one year in that Tahasil area. "
                "Transferred government employees and women married within the past year may get relaxation. "
                "The Tahasil decides after checking your proofs."
            ),
            "purpose": (
                "You'll need it when school, a scheme, or another office asks you to prove where you live."
            ),
            "fee": (
                "On the official eDistrict Odisha portal there is no government service charge for residence "
                "certificate. A centre may still collect a separate service charge for helping you apply — "
                "please ask at the counter."
            ),
            "processing": (
                "Official eDistrict Odisha O R T P S timeline for residence certificate is about ten working "
                "days. Keep your acknowledgement number to track status online."
            ),
        },
        "extra_keywords": ["residence", "residential", "tahasil", "edistrict", "resident"],
    },
    {
        "key": "voter",
        "names": ["voter ID", "voter card", "EPIC", "voter ID card", "election card"],
        "section": "10. Voter ID (EPIC) Services",
        "answers": {
            "definition": (
                "We can help with your voter I D or E P I C — whether it's a new card, a shift of address, "
                "a correction, or a replacement, following Election Commission rules."
            ),
            "apply": (
                "Tell us if you need a new registration, address shift, correction, or replacement, "
                "and we'll follow the current Election Commission form for that — online or with centre assistance."
            ),
            "location": (
                "You can apply through the official Election Commission / voter portal, a C S C, "
                "or get help at a Jana Seva Kendra."
            ),
            "eligibility": (
                "You should be an Indian citizen, living in that constituency, and at least eighteen years old. "
                "Enrol only once at your correct residence under Election Commission rules."
            ),
            "documents": (
                "For a new registration, bring a recent photo, age proof, and residence proof. "
                "For correction or shifting, bring your existing E P I C or roll details and supporting proof. "
                "For a replacement, bring your existing E P I C details and the required declaration."
            ),
            "purpose": (
                "It's for getting a new voter I D, shifting address, correcting details, or replacing a lost card."
            ),
            "fee": (
                "Follow Election Commission / portal fee rules for the service you need. "
                "Ask at the centre about any separate facilitation charge."
            ),
            "processing": (
                "After submission, track on the official voter portal with your reference details. "
                "Timelines depend on electoral roll processes."
            ),
        },
        "extra_keywords": ["voter", "epic", "election", "correction"],
    },
    {
        "key": "pension",
        "names": [
            "pension",
            "Madhu Babu Pension Yojana",
            "Madhu Babu pension",
            "MBPY",
            "social security pension",
        ],
        "section": "Pension",
        "answers": {
            "definition": (
                "On this helpline, pension usually means Odisha social security pensions such as "
                "Madhu Babu Pension Yojana under S S E P D — monthly support for eligible elderly, "
                "widow, or disability categories."
            ),
            "eligibility": (
                "Madhu Babu Pension Yojana is for eligible elderly, widow, and disability categories "
                "under Odisha S S E P D rules. Age, income, and other criteria are checked by the Block "
                "or urban local body."
            ),
            "documents": (
                "For Madhu Babu Pension, typically carry Aadhaar, age proof, residence proof, bank "
                "passbook, passport photos, and category proofs such as disability certificate or widow "
                "documents as applicable. Confirm the checklist at your Block or municipality."
            ),
            "apply": (
                "Collect and fill the Madhu Babu Pension form at your Block Development Office or urban "
                "local body, or follow the current S S E P D application channel, then track with your acknowledgment."
            ),
            "location": (
                "Apply for Madhu Babu Pension Yojana at your Block Development Office, urban local body, "
                "or the designated S S E P D counter. Jana Seva can guide you on the form."
            ),
            "purpose": (
                "It provides monthly social security support under Madhu Babu Pension Yojana for eligible citizens."
            ),
            "fee": (
                "Madhu Babu Pension Yojana application through the government channel is generally free of a "
                "service fee. Confirm any local photocopy or form charges at the Block or municipality counter."
            ),
            "processing": (
                "Pension sanction timing for Madhu Babu Pension Yojana depends on Block or urban local body "
                "verification and S S E P D. Keep your acknowledgment and track status on the S S E P D portal."
            ),
            "status": (
                "For Odisha social security pensions such as Madhu Babu Pension Yojana, check status on the "
                "official S S E P D Odisha website under Beneficiary Services — Track Your Application Status, "
                "using your application or diary number."
            ),
        },
        "extra_keywords": ["pension", "mbpy", "madhu babu", "ssepd"],
    },
    {
        "key": "complaint",
        "names": ["complaint", "grievance", "helpline complaint"],
        "section": "Complaint",
        "answers": {
            "definition": (
                "A complaint or grievance on this helpline is a ticket we create when you describe a service "
                "problem. Say register complaint, briefly describe the issue, and I will share a ticket number."
            ),
            "eligibility": (
                "Any caller can register a complaint on this helpline about Jana Seva or related service issues."
            ),
            "documents": (
                "For a helpline complaint you mainly need a clear description of the issue. If you have an "
                "application number, Aadhaar, or prior ticket number, share those so the team can locate your case."
            ),
            "apply": (
                "Say register complaint, then briefly describe the issue. I will create a ticket and share the "
                "ticket number for follow-up."
            ),
            "location": (
                "You can register a complaint right now on this helpline — say register complaint and describe "
                "the issue. You may also visit a Jana Seva Kendra with your details."
            ),
            "purpose": (
                "Use a complaint when a service application or centre experience needs follow-up through a ticket."
            ),
            "fee": (
                "Registering a complaint on this helpline does not require a fee."
            ),
            "processing": (
                "After you register, keep the ticket number. Resolution time depends on the issue and the team handling it."
            ),
            "status": (
                "Please tell me your complaint ticket number — for example 1 or 0001 — or the phone number "
                "registered with the ticket, and I will look up the status."
            ),
        },
        "extra_keywords": ["complaint", "grievance", "ticket"],
    },
]


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        key = " ".join(x.lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append(x.strip())
    return out


def _intent_keywords(intent: str) -> list[str]:
    return {
        "definition": ["what", "tell", "explain", "about", "mean", "describe"],
        "purpose": ["why", "purpose", "needed", "required", "where", "when", "for"],
        "eligibility": ["who", "eligib", "eligibility", "qualify", "can", "get", "age", "unmarried"],
        "documents": ["document", "documents", "papers", "checklist", "proofs", "needed"],
        "apply": ["how", "apply", "application", "steps", "process"],
        "location": ["where", "apply", "centre", "center", "office", "kendra", "kahan", "submit"],
        "timing": ["when", "released", "release", "payment", "instalment"],
        "amount": ["how", "much", "money", "benefit", "amount", "rupees", "given"],
        "fee": ["fee", "fees", "cost", "charge", "charges", "price"],
        "processing": ["processing", "time", "long", "days", "timeline", "how"],
        "status": ["status", "track", "tracking", "pending", "check"],
    }.get(intent, [])


def build_catalog() -> dict:
    qa_pairs: list[dict] = []
    kb = _load_structured_kb()
    services = _apply_kb_to_services(SERVICES, kb)
    contact = _kb_answers(kb, "contact")
    scope = _kb_answers(kb, "scope")
    checklist = _kb_answers(kb, "checklist")
    banking = _kb_answers(kb, "banking")

    # Meta / scope
    meta = [
        {
            "question": "What services do you provide?",
            "variants": [
                "What services are available?",
                "What can you help me with?",
                "What schemes do you have?",
                "List of services",
                "Which certificates can you help with?",
                "What information do you have?",
                "Services do you provide",
                "What all services are there?",
                "What can you do?",
                "How can you help me?",
                "Tell me your services",
                "Available services",
                "Aap kya help kar sakte ho",
                "Kaun kaun se services hain",
            ],
            "answer": scope.get(
                "definition",
                "Of course — I can help you with Subhadra Scheme, legal documents, caste certificate, "
                "income certificate, Aadhaar, PAN, bonafide, residence certificate, and voter I D. "
                "Which one shall we talk about?",
            ),
            "keywords": ["services", "schemes", "available", "list", "provide", "offer", "what"],
            "section": "1. Scope",
        },
        {
            "question": "Who are you?",
            "variants": [
                "What is your name?",
                "Introduce yourself",
                "Who am I speaking to?",
                "Are you a bot?",
            ],
            "answer": scope.get(
                "identity",
                "You're speaking with the Jana Seva Odisha Service Helpline. "
                "I'm here to help with government service information — what can I help you with today?",
            ),
            "keywords": ["who", "name", "introduce"],
            "section": "_meta",
        },
        {
            "question": "What is Jana Seva?",
            "variants": [
                "Is Jana Seva a government office?",
                "Is Jana Seva government?",
                "Tell me about Jana Seva",
                "Who runs Jana Seva?",
                "Is this a government helpline?",
            ],
            "answer": scope.get(
                "jana_seva",
                "Jana Seva Odisha is an independent service centre — not a government office. "
                "We can help you with applications, but the final approval of certificates or benefits "
                "always comes from the concerned government office.",
            ),
            "keywords": ["jana", "seva", "government", "independent", "what", "who"],
            "section": "1. Scope",
        },
        {
            "question": "What is the exact fee?",
            "variants": [
                "How much is the fee?",
                "How much fees?",
                "What is the cost?",
                "What are the charges?",
                "Is there any fee?",
                "Tell me the price",
            ],
            "answer": FEE_ANSWER,
            "keywords": ["exact", "fee", "fees", "cost", "how", "much", "charge", "charges", "price"],
            "section": "1. Scope",
        },
        {
            "question": "What is the processing time?",
            "variants": [
                "How long does it take?",
                "How many days will it take?",
                "What is the timeline?",
                "When will it be ready?",
                "How long to process?",
            ],
            "answer": PROCESSING_ANSWER,
            "keywords": ["processing", "time", "how", "long", "days", "timeline", "tat"],
            "section": "12. Preparation checklist",
        },
        {
            "question": "What is the address of Jana Seva?",
            "variants": [
                "Where is Jana Seva located?",
                "What is your address?",
                "Jana Seva Kendra address",
                "Where is the centre?",
                "Where is Jana Seva Kendra?",
                "Office address",
            ],
            "answer": contact.get(
                "address",
                "Our listed address is Jana Seva Kendra, Kalabuda, Kendrapara, Odisha, pin seven five four one five three.",
            ),
            "keywords": ["address", "location", "where", "kendra", "kalabuda", "kendrapara", "office"],
            "section": "13. Website contact details",
        },
        {
            "question": "What is your phone number?",
            "variants": [
                "What is the contact number?",
                "Give me the phone number",
                "How can I call you?",
                "Jana Seva phone number",
                "Mobile number of Jana Seva",
                "Subhadra helpline",
                "What is Subhadra helpline number?",
            ],
            "answer": contact.get(
                "phone",
                "The contact number listed in the guide is +91 1234567890. "
                "For Subhadra Scheme specifically, the official state helpline is one four six seven eight.",
            ),
            # Avoid bare "mobile"/"number" — those collide with Aadhaar mobile-update follow-ups.
            "keywords": ["phone", "contact", "helpline", "14678", "call you", "jana seva phone"],
            "section": "13. Website contact details",
        },
        {
            "question": "What is the website?",
            "variants": [
                "What is your website?",
                "Jana Seva website",
                "Website address",
                "Official website",
                "janasevaodisha.com",
                "Subhadra portal",
                "Subhadra website",
            ],
            "answer": contact.get(
                "website",
                "The website listed in the guide is janasevaodisha.com. "
                "For Subhadra, use the official portal subhadra.odisha.gov.in.",
            ),
            "keywords": ["website", "site", "url", "online", "janasevaodisha", "subhadra"],
            "section": "13. Website contact details",
        },
        {
            "question": "What is the common preparation checklist?",
            "variants": [
                "Common citizen preparation checklist",
                "What should I carry when I apply?",
                "What should I bring to the centre?",
                "Preparation checklist",
                "Citizen checklist",
                "What do I need to prepare?",
                "General checklist before applying",
                "What should I keep ready?",
            ],
            "answer": checklist.get(
                "definition",
                "Carry originals and self-attested photocopies. Keep your Aadhaar-linked mobile ready for O T P. "
                "Use the same spelling for name, date of birth, and address across papers. "
                "Never share O T Ps, passwords, or bank P I Ns with an intermediary.",
            ),
            "keywords": [
                "preparation", "checklist", "carry", "bring", "otp", "originals", "photocopy",
                "prepare", "citizen", "general",
            ],
            "section": "12. Common citizen preparation checklist",
        },
        {
            "question": "Do you provide banking services?",
            "variants": [
                "Tell me about banking service",
                "What banking services do you have?",
                "Is banking available?",
                "Banking Service",
                "Can I do banking here?",
                "All services link",
            ],
            "answer": banking.get(
                "definition",
                "The website lists Banking Service and All Services, but this guide doesn't have the detailed "
                "transactions, eligibility, or fees. Please check janasevaodisha.com or ask at the centre "
                "for the current banking options.",
            ),
            "keywords": ["banking", "bank", "all services", "menu", "navigation"],
            "section": "11. Additional services mentioned in site navigation",
        },
        {
            "question": "Is Subhadra for pregnant women?",
            "variants": [
                "Is Subhadra a maternity scheme?",
                "Is Subhadra only for pregnant ladies?",
                "Subhadra pregnant women scheme?",
                "Is Subhadra for pregnancy?",
            ],
            "answer": (
                "No — Subhadra is Odisha's flagship women's financial empowerment scheme, not a maternity "
                "or pregnant-women-only scheme. Eligible women can get yearly support under the official rules "
                "on subhadra.odisha.gov.in."
            ),
            "keywords": ["subhadra", "pregnant", "maternity", "pregnancy", "women"],
            "section": "2. Subhadra Scheme",
            "intent": "definition",
            "service": "subhadra",
        },
        {
            "question": "What is Subhadra helpline number?",
            "variants": [
                "Subhadra helpline",
                "Subhadra customer care",
                "Call Subhadra helpline",
                "14678",
            ],
            "answer": (
                "The official Subhadra helpline is one four six seven eight. "
                "You can also use the portal subhadra.odisha.gov.in."
            ),
            "keywords": ["subhadra", "helpline", "14678", "phone", "contact"],
            "section": "2. Subhadra Scheme",
            "intent": "apply",
            "service": "subhadra",
        },
    ]
    qa_pairs.extend(meta)

    # Topic-specific questions answer narrow asks (status, rejection, DBT, etc.)
    # before broad service intent groups can collapse them into a generic answer.
    for topic_key, topic in (kb.get("topics") or {}).items():
        topic_title = str(topic.get("title") or topic_key)
        for item in _kb_curated_qas(kb, str(topic_key)):
            item.setdefault("section", topic_title)
            item.setdefault("service", str(topic_key))
            qa_pairs.append(item)

    for svc in services:
        names = svc["names"]
        primary = names[0]
        for intent, answer in svc["answers"].items():
            templates = list(WH_TEMPLATES.get(intent, [])) + list(EXTRA_WH_TEMPLATES.get(intent, []))
            questions: list[str] = []
            for name in names:
                for tmpl in templates:
                    # Skip awkward "an Subhadra" / "a income" via simple fix
                    q = tmpl.format(name=name)
                    q = q.replace("a Subhadra", "Subhadra").replace("an Subhadra", "Subhadra")
                    q = q.replace("a income", "an income").replace("an caste", "a caste")
                    q = q.replace("an bonafide", "a bonafide").replace("an residence", "a residence")
                    q = q.replace("an voter", "a voter").replace("an PAN", "a PAN")
                    q = q.replace("an Aadhaar", "Aadhaar").replace("a Aadhaar", "Aadhaar")
                    questions.append(q)
            questions = _dedupe_preserve(questions)
            if not questions:
                continue
            kws = _dedupe_preserve(
                list(svc.get("extra_keywords") or []) + _intent_keywords(intent) + [primary.lower()]
            )
            item = {
                "question": questions[0],
                "variants": questions[1:],
                "answer": answer,
                "keywords": kws[:24],
                "section": svc["section"],
                "intent": intent,
                "service": svc["key"],
            }
            # Attach localized answers when fingerprints match known i18n templates
            try:
                from services.conversation.multilang_ivr import _ANSWER_FINGERPRINTS, _ANSWER_I18N

                low = answer.lower()
                for needle, key in _ANSWER_FINGERPRINTS:
                    if needle in low:
                        hi = (_ANSWER_I18N.get(key) or {}).get("hi")
                        od = (_ANSWER_I18N.get(key) or {}).get("or")
                        if hi:
                            item["answer_hi"] = hi
                        if od:
                            item["answer_or"] = od
                        break
            except Exception:
                pass
            qa_pairs.append(item)

    kb_ver = str(kb.get("version") or "")
    return {
        "source": "Jana_Seva_Odisha_Service_Guide.pdf + structured official web KB",
        "research_date": "2026-12-09",
        "structured_kb_version": kb_ver,
        "helpline_name": "Jana Seva Odisha Service Helpline",
        "notes": (
            "Spoken IVR answers from the service guide plus structured official facts "
            "(Subhadra WCD guideline, eDistrict Odisha, UIDAI, authorised PAN channels). "
            "Includes WH permutations. Government fee vs centre service charge kept separate. "
            "Corrected Subhadra age to 21–under 60; rejected pregnant-women marketing copy."
        ),
        "qa_pairs": qa_pairs,
    }


def main() -> None:
    catalog = build_catalog()
    # Count expanded size after variants
    expanded = 0
    for item in catalog["qa_pairs"]:
        expanded += 1 + len(item.get("variants") or [])
    OUT.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"Core groups: {len(catalog['qa_pairs'])}")
    print(f"Expanded Q variants: {expanded}")


if __name__ == "__main__":
    main()
