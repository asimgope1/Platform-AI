"""IVR multilingual support: English, Hindi, Hinglish, Odia.

- Detect caller's language from text (script + Hinglish cues)
- Normalize HI/Hinglish/OR questions toward English retrieval keys
- Localize curated English answers into Hindi / Odia speech
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

# Roman Hinglish / common Odia-English mixed cues
_HINGLISH_CUES = re.compile(
    r"(?i)\b("
    r"kya|hai|hain|hoon|kaise|kaisa|kahan|kab|kitna|kitne|chahiye|batao|bataiye|bataiye|"
    r"mujhe|meri|mera|aap|hum|karna|kare|karo|milega|milenge|lagta|sakte|sakta|"
    r"ke\s+bare|bare\s+me|baare\s+mein|ke\s+liye|se\s+baat|agent\s+se|"
    r"kya\s+hai|kaise\s+apply|kab\s+milega|kitna\s+fee|"
    r"କଣ|କେମିତି|କେଉଁଠି|କେବେ|କେତେ|ଚାହିଁ|କୁହନ୍ତୁ"
    r")\b"
)

_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_ODIA = re.compile(r"[\u0b00-\u0b7f]")

# Phrase → English retrieval-friendly rewrite (Hinglish / Hindi / Odia)
_QUERY_REWRITES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # Services / meta
    (re.compile(r"(?i)\b(kaun\s+kaun\s+se\s+services|services\s+kya|kya\s+services|aap\s+kya\s+help)\b"), "What services do you provide?"),
    (re.compile(r"(?i)\b(aap\s+kaun\s+ho|tum\s+kaun\s+ho|aapka\s+naam)\b"), "Who are you?"),
    (re.compile(r"(?i)\b(jana\s*seva\s+kya\s+hai|jana\s*seva\s+government)\b"), "What is Jana Seva?"),
    # Subhadra
    (re.compile(r"(?i)\b(?:till|up\s+to|what|maximum|kitn[ei]).{0,30}\bage\b.{0,40}\bsubhadra\b|\bsubhadra\b.{0,40}\bage\b"), "What is the age limit for Subhadra?"),
    (re.compile(r"(?i)\b(subhadra\s+(kya\s+hai|ke\s+bare)|subhadra\s+yojan[ae]?)\b"), "What is Subhadra Scheme?"),
    (re.compile(r"(?i)\b(subhadra\s+(kaun|eligibility|eligible)|kaun\s+apply\s+kar\s+sake\s+subhadra)\b"), "Who can apply for Subhadra?"),
    (re.compile(r"(?i)\b(subhadra\s+(documents?|papers|checklist)|subhadra\s+ke\s+liye\s+(kya|kaun\s+se)\s+document)\b"), "What documents are needed for Subhadra?"),
    (re.compile(r"(?i)\b(subhadra\s+(kab|release|milega|payment)|subhadra\s+benefit\s+kab)\b"), "When is the Subhadra benefit released?"),
    (re.compile(r"(?i)\b(subhadra\s+(kaise|apply|application)|subhadra\s+kaise\s+apply)\b"), "How do I apply for Subhadra?"),
    (re.compile(r"सुभद्रा.{0,40}(आवेदन\s*कैसे|आवेदन\s*प्रक्रिया|अप्लाई\s*कैसे|फॉर्म\s*कैसे|आवेदन\s*कहाँ|कैसे\s*आवेदन|कैसे\s*अप्लाई)"), "How do I apply for Subhadra?"),
    (re.compile(r"सुभद्रा.{0,40}(बेनिफिट्स?|लाभ|फायद[ेा])"), "What are the benefits of Subhadra Scheme?"),
    (re.compile(r"सुभद्रा.{0,40}(दस्तावे[जज़]|डॉक्यूमेंट)"), "What documents are needed for Subhadra?"),
    (re.compile(r"सुभद्रा.{0,40}(पात्रता|कौन\s*आवेदन|कौन\s*पात्र|एलिजिबल|योग्य)"), "Who can apply for Subhadra?"),
    (re.compile(r"सुभद्रा.{0,40}(के बारे|बारे में|बताइए|बताओ|क्या है|योजना)"), "What is Subhadra Scheme?"),
    (re.compile(r"ସୁଭଦ୍ରା.{0,40}(ବିଷୟ|କଣ|କୁହ|ଯୋଜନା)"), "What is Subhadra Scheme?"),
    # Income
    (re.compile(r"(?i)\b(income\s+(certificate\s+)?kya\s+hai|income\s+cert(ificate)?\s+ke\s+bare)\b"), "What is income certificate?"),
    (re.compile(r"(?i)\b(income\s+(certificate\s+)?(documents?|papers|checklist)|income\s+ke\s+liye\s+document)\b"), "What documents are needed for income certificate?"),
    (re.compile(r"(?i)\b(income\s+(certificate\s+)?(kaun|eligibility|eligible)|kaun\s+(le|get|apply).*income)\b"), "Who can apply for income certificate?"),
    (re.compile(r"(?i)\b(income\s+(certificate\s+)?(kaise|apply|milega)|income\s+kaise\s+banega)\b"), "How do I apply for income certificate?"),
    # Caste
    (re.compile(r"(?i)\b(caste\s+(certificate\s+)?kya\s+hai|jati\s+praman|जाति\s*प्रमाण)\b"), "What is a caste certificate?"),
    (re.compile(r"(?i)\b(caste\s+(certificate\s+)?(documents?|papers|checklist)|caste\s+(certificate\s+)?ke\s+liye\s+(kya\s+|kaun\s+se\s+)?documents?)\b"), "What documents are needed for caste certificate?"),
    (re.compile(r"(?i)\bcaste\s+certificate\s+ke\s+liye\s+document\b"), "What documents are needed for caste certificate?"),
    (re.compile(r"(?i)\b(caste\s+(certificate\s+)?(kaise|apply)|caste\s+kaise\s+banega)\b"), "How do I apply for caste certificate?"),
    # Bonafide
    (re.compile(r"(?i)\b(bonafide|bona\s*fide|one\s+of\s+(?:our\s+)?five).{0,20}(kya\s+hai|ke\s+bare)\b"), "What is a bonafide certificate?"),
    (re.compile(r"(?i)\b(bonafide|bona\s*fide).{0,20}(kyun|kyu|kis\s+liye|needed)\b"), "Why is a bonafide certificate needed?"),
    (re.compile(r"(?i)\b(bonafide|bona\s*fide).{0,20}(documents?|papers|checklist)\b"), "What documents are needed for bonafide certificate?"),
    # "chahiye" alone is desire/need, not purpose — avoid stealing compound PAN+bonafide asks

    # Residence / Aadhaar / PAN / Voter
    (re.compile(r"(?i)\b(residence|residential|nativity).{0,20}(kya\s+hai|ke\s+bare)\b"), "What is a residence certificate?"),
    (re.compile(r"(?i)\b(residence|residential).{0,20}(documents?|papers|checklist|kaise)\b"), "What documents are needed for residence certificate?"),
    (re.compile(r"(?i)\b(aadhaar|aadhar|adhaar).{0,20}(update|documents?|kaise|kya)\b"), "How do I update Aadhaar?"),
    (re.compile(r"(?i)\b(pan\s*(card)?).{0,20}(kya\s+hai|ke\s+bare|kaise|documents?)\b"), "What is PAN card?"),
    (re.compile(r"(?i)\b(voter|epic|election\s+card).{0,20}(kya|kaise|correction|update)\b"), "Tell me about voter ID or EPIC services."),
    # Fee / time
    (re.compile(r"(?i)\b(kitna\s+(fee|fees|charge|cost)|fee\s+kitna|fees\s+kitna|kharcha\s+kitna)\b"), "What is the exact fee?"),
    (re.compile(r"(?i)\b(kitne\s+din|kab\s+tak|kitna\s+time|processing\s+time|kitne\s+din\s+me)\b"), "What is the processing time?"),
    # Devanagari shortcuts
    (re.compile(r"आय(?:\s*प्रमाण)?|इनकम(?:\s+टैक्स)?\s*सर्टिफिकेट|(?<!\S)आए[।.,!?]?(?!\S)"), "What is income certificate?"),
    (re.compile(r"जाति\s*प्रमाण|कास्ट\s*सर्टिफिकेट"), "What is a caste certificate?"),
    (re.compile(r"सुभद्रा"), "What is Subhadra Scheme?"),
    (re.compile(r"आधार.{0,40}(दस्तावेज|डॉक्यूमेंट|अपडेट|सुधार)"), "How do I update Aadhaar?"),
    (re.compile(r"आधार"), "What Aadhaar services do you provide?"),
    (re.compile(r"पैन\s*कार्ड|पैन"), "What is PAN card?"),
    (re.compile(r"निवास\s*प्रमाण|रेसिडेंस"), "What is a residence certificate?"),
    (re.compile(r"बोनाफाइड|बोनाफाइट|बोनाफायर"), "What is a bonafide certificate?"),
    (re.compile(r"वोटर|मतदाता"), "Tell me about voter ID or EPIC services."),
    # Odia script shortcuts
    (re.compile(r"ଆୟ\s*ପ୍ରମାଣ|ଇନକମ"), "What is income certificate?"),
    (re.compile(r"ଜାତି\s*ପ୍ରମାଣ"), "What is a caste certificate?"),
    (re.compile(r"ସୁଭଦ୍ରା"), "What is Subhadra Scheme?"),
    (re.compile(r"ଆଧାର.{0,40}(ଡକ୍ୟୁମେଣ୍ଟ|ଅପଡେଟ)"), "How do I update Aadhaar?"),
    (re.compile(r"ଆଧାର"), "What Aadhaar services do you provide?"),
    (re.compile(r"ପ୍ୟାନ|ପାନ"), "What is PAN card?"),
    (re.compile(r"ବସତି|ରେସିଡେନ୍ସ"), "What is a residence certificate?"),
)

# Native hi/or helpline answers. English curated catalog is source of truth —
# localize_spoken_answer must NOT overwrite English with these "en" strings.
_ANSWER_I18N: Dict[str, Dict[str, str]] = {
    "income_def": {
        "en": "An income certificate is the official paper that shows how much you or your family earn. On eDistrict Odisha, income of all members living in a common mess from salary, business, agriculture, and other sources for the previous financial year is considered.",
        "hi": "इनकम सर्टिफिकेट वो ऑफिशियल पेपर है जिसमें आप या आपके परिवार की आमदनी लिखी होती है। ई-डिस्ट्रिक्ट ओडिशा में पिछले वित्तीय वर्ष की परिवार की सारी आमदनी — सैलरी, व्यापार, खेती वगैरह — देखी जाती है।",
        "or": "ଇନକମ ସାର୍ଟିଫିକେଟ ହେଉଛି ସେହି ସରକାରୀ କାଗଜ ଯେଉଁଥିରେ ଆପଣ କିମ୍ବା ଆପଣଙ୍କ ପରିବାରର ଆୟ ଲେଖାଥାଏ। ଇ-ଡିଷ୍ଟ୍ରିକ୍ଟ ଓଡ଼ିଶାରେ ପୂର୍ବ ଆର୍ଥିକ ବର୍ଷର ପରିବାରର ସମସ୍ତ ଆୟ — ଦରମା, ବ୍ୟବସାୟ, କୃଷି ଇତ୍ୟାଦି — ବିଚାର କରାଯାଏ।",
    },
    "caste_def": {
        "en": "A caste certificate is the paper that shows your caste identity — schools, jobs, and schemes often ask for it. Categories can be S C, S T, O B C or S E B C, but the revenue office decides only after checking your records.",
        "hi": "कास्ट सर्टिफिकेट वो कागज़ है जो आपकी जाति दिखाता है — स्कूल, नौकरी और योजनाओं में अक्सर मांगा जाता है। कैटेगरी एससी, एसटी, ओबीसी या एसईबीसी हो सकती है, लेकिन फैसला राजस्व ऑफिस आपके कागज़ देखने के बाद ही करता है।",
        "or": "ଜାତି ପ୍ରମାଣପତ୍ର ଆପଣଙ୍କ ଜାତି ଦେଖାଏ — ସ୍କୁଲ୍, ଚାକିରି ଓ ଯୋଜନାରେ ପ୍ରାୟତଃ ମାଗାଯାଏ। ବର୍ଗ ଏସସି, ଏସଟି, ଓବିସି କିମ୍ବା ଏସଇବିସି ହୋଇପାରେ, କିନ୍ତୁ ରାଜସ୍ୱ ଅଫିସ୍ ଆପଣଙ୍କ ରେକର୍ଡ ଦେଖିବା ପରେ ନିଷ୍ପତ୍ତି ନିଏ।",
    },
    "subhadra_def": {
        "en": "Sure, happy to help! Subhadra is Odisha's financial support scheme for women — up to fifty thousand rupees over five years. Would you like to know about eligibility or how to apply?",
        "hi": "जी ज़रूर! सुभद्रा ओडिशा की महिलाओं के लिए आर्थिक सहायता योजना है — पाँच साल में पचास हज़ार रुपये तक मिलते हैं। क्या आप पात्रता या आवेदन प्रक्रिया जानना चाहेंगे?",
        "or": "ନିଶ୍ଚୟ! ସୁଭଦ୍ରା ଓଡ଼ିଶାର ମହିଳାଙ୍କ ଆର୍ଥିକ ସହାୟତା ଯୋଜନା — ପାଞ୍ଚ ବର୍ଷରେ ପଚାଶ ହଜାର ଟଙ୍କା ପର୍ଯ୍ୟନ୍ତ ମିଳେ। ଯୋଗ୍ୟତା ନା ଆବେଦନ ପ୍ରକ୍ରିୟା ଜାଣିବାକୁ ଚାହାଁନ୍ତି?",
    },
    "subhadra_elig": {
        "en": "Good question! Odisha women aged twenty-one to below sixty with an NFSA/SFSS ration card — or family income up to two point five lakh — can apply. Would you like the document list?",
        "hi": "अच्छा सवाल है! ओडिशा की इक्कीस से साठ साल की निवासी महिलाएँ, जिनका राशन कार्ड है या पारिवारिक आय ढाई लाख तक है, आवेदन कर सकती हैं। क्या आप दस्तावेज़ जानना चाहेंगे?",
        "or": "ଭଲ ପ୍ରଶ୍ନ! ଓଡ଼ିଶାର ଏକୋଇଶରୁ ଷାଠିଏ ବର୍ଷର ବାସିନ୍ଦା ମହିଳା, ଯାହାଙ୍କର ରେସନ୍ କାର୍ଡ ଅଛି ବା ଆୟ ଅଢ଼େଇ ଲକ୍ଷ ପର୍ଯ୍ୟନ୍ତ, ଆବେଦନ କରିପାରିବେ। ଡକ୍ୟୁମେଣ୍ଟ ଜାଣିବାକୁ ଚାହାଁନ୍ତି କି?",
    },
    "subhadra_apply": {
        "en": "Of course! You can apply at subhadra.odisha.gov.in or your nearest Mo Seva Kendra or Anganwadi Centre. Would you like to know the documents needed?",
        "hi": "जी बिल्कुल! आप subhadra.odisha.gov.in पर या अपने नज़दीकी मो सेवा केंद्र या आंगनवाड़ी केंद्र में आवेदन कर सकते हैं। क्या आप ज़रूरी दस्तावेज़ जानना चाहेंगे?",
        "or": "ନିଶ୍ଚୟ! ଆପଣ subhadra.odisha.gov.in କିମ୍ବା ନିକଟତମ ମୋ ସେବା କେନ୍ଦ୍ରରେ ଆବେଦନ କରିପାରିବେ। କଣ ଦରକାରୀ ଡକ୍ୟୁମେଣ୍ଟ ଜାଣିବାକୁ ଚାହାଁନ୍ତି?",
    },
    "subhadra_docs": {
        "en": "Here is what you need — Aadhaar card, Aadhaar-linked mobile number, an active bank account for DBT, and your ration card if available. Shall I explain how to apply?",
        "hi": "जी, इसके लिए आधार कार्ड, आधार से लिंक मोबाइल नंबर, डीबीटी वाला बैंक खाता और राशन कार्ड चाहिए। क्या मैं आवेदन प्रक्रिया बताऊँ?",
        "or": "ହଁ, ଏଥିପାଇଁ ଆଧାର କାର୍ଡ, ଲିଙ୍କ୍ ମୋବାଇଲ୍ ନମ୍ବର, ଡିବିଟି ବ୍ୟାଙ୍କ ଖାତା ଏବଂ ଥିଲେ ରେସନ୍ କାର୍ଡ ଦରକାର। ଆବେଦନ ପ୍ରକ୍ରିୟା କହିବି କି?",
    },
    "subhadra_benefits": {
        "en": "Great question! Eligible women get ten thousand rupees a year — up to fifty thousand over five years — directly to their bank account. Would you like to check eligibility?",
        "hi": "जी! पात्र महिलाओं को हर साल दस हज़ार रुपये — पाँच साल में पचास हज़ार — सीधे बैंक खाते में मिलते हैं। क्या आप पात्रता जानना चाहेंगे?",
        "or": "ହଁ! ଯୋଗ୍ୟ ମହିଳାଙ୍କୁ ବର୍ଷକୁ ଦଶ ହଜାର — ପାଞ୍ଚ ବର୍ଷରେ ପଚାଶ ହଜାର ଟଙ୍କା — ସିଧା ବ୍ୟାଙ୍କ ଖାତାରେ ମିଳେ। ଯୋଗ୍ୟତା ଜାଣିବାକୁ ଚାହାଁନ୍ତି କି?",
    },
    "fee": {
        "en": "I don't have the exact fee amount with me right now. Please check with the office or official portal, and keep the government fee separate from any service charge. If you'd like, I can transfer you to an agent — just say yes, or press 9.",
        "hi": "सटीक फीस अभी मेरे पास नहीं है। ऑफिस या ऑफिशियल पोर्टल से पूछ लें, और सरकारी फीस को सर्विस चार्ज से अलग रखें। चाहें तो मैं एजेंट से जोड़ सकती हूँ — हाँ बोलिए, या 9 दबा दीजिए।",
        "or": "ସଠିକ୍ ଫିସ୍ ଏବେ ମୋ ପାଖରେ ନାହିଁ। କାର୍ଯ୍ୟାଳୟ କିମ୍ବା ସରକାରୀ ପୋର୍ଟାଲରୁ ପଚାରନ୍ତୁ, ଏବଂ ସରକାରୀ ଫିସକୁ ସେବା ଚାର୍ଜଠାରୁ ଅଲଗା ରଖନ୍ତୁ। ଚାହିଁଲେ ମୁଁ ଏଜେଣ୍ଟଙ୍କ ସହ ଯୋଡ଼ିପାରିବି — ହଁ କୁହନ୍ତୁ, କିମ୍ବା 9 ଦବାନ୍ତୁ।",
    },
    "processing": {
        "en": "I don't have a fixed timeline for that. The office will confirm how long it takes, so please keep your acknowledgement number handy to track it. If you'd like, I can transfer you to an agent — just say yes, or press 9.",
        "hi": "इसका तय समय मेरे पास नहीं है। ऑफिस बताएगा कितना लगेगा, इसलिए acknowledgement नंबर संभाल कर रखें। चाहें तो मैं एजेंट से जोड़ सकती हूँ — हाँ बोलिए, या 9 दबा दीजिए।",
        "or": "ଏହାର ନିର୍ଦ୍ଧାରିତ ସମୟ ମୋ ପାଖରେ ନାହିଁ। କାର୍ଯ୍ୟାଳୟ କେତେ ସମୟ ଲାଗିବ କହିବେ, ତେଣୁ acknowledgement ନମ୍ବର ରଖନ୍ତୁ। ଚାହିଁଲେ ମୁଁ ଏଜେଣ୍ଟଙ୍କ ସହ ଯୋଡ଼ିପାରିବି — ହଁ କୁହନ୍ତୁ, କିମ୍ବା 9 ଦବାନ୍ତୁ।",
    },
    "services": {
        "en": "Of course — I can help you with Subhadra Scheme, legal documents, caste certificate, income certificate, Aadhaar, PAN, bonafide, residence certificate, and voter I D. Which one shall we talk about?",
        "hi": "बिल्कुल — मैं सुभद्रा योजना, लीगल डॉक्यूमेंट, कास्ट सर्टिफिकेट, इनकम सर्टिफिकेट, आधार, पैन, बोनाफाइड, रेसिडेंस और वोटर आईडी में मदद कर सकती हूँ। किसके बारे में बात करें?",
        "or": "ନିଶ୍ଚୟ — ମୁଁ ସୁଭଦ୍ରା ଯୋଜନା, ଲିଗାଲ ଡକ୍ୟୁମେଣ୍ଟ, ଜାତି ପ୍ରମାଣପତ୍ର, ଆୟ ପ୍ରମାଣପତ୍ର, ଆଧାର, ପ୍ୟାନ, ବୋନାଫାଇଡ, ବସତି ପ୍ରମାଣପତ୍ର ଓ ଭୋଟର ଆଇଡିରେ ସାହାଯ୍ୟ କରିପାରିବି। କେଉଁଟି ବିଷୟରେ କଥା ହେବ?",
    },
    "nocov": {
        "en": "I'm sorry, I don't have that information with me. If you'd like, I can transfer you to an agent who may be able to help — just say yes, or press 9.",
        "hi": "माफ़ कीजिए, ये जानकारी मेरे पास नहीं है। चाहें तो मैं एजेंट से जोड़ सकती हूँ जो मदद कर सकें — हाँ बोलिए, या 9 दबा दीजिए।",
        "or": "କ୍ଷମା କରନ୍ତୁ, ଏହି ସୂଚନା ମୋ ପାଖରେ ନାହିଁ। ଚାହିଁଲେ ମୁଁ ଏଜେଣ୍ଟଙ୍କ ସହ ଯୋଡ଼ିପାରିବି ଯେଉଁମାନେ ସାହାଯ୍ୟ କରିପାରନ୍ତି — ହଁ କୁହନ୍ତୁ, କିମ୍ବା 9 ଦବାନ୍ତୁ।",
    },
    "caste_docs": {
        "en": "Most people bring Aadhaar, residence proof, father’s caste certificate if they have it, birth certificate, a photo, and signature. Sometimes they also ask for family or school records.",
        "hi": "ज़्यादातर लोग आधार, निवास प्रमाण, अगर हो तो पिता का जाति प्रमाणपत्र, जन्म प्रमाणपत्र, फोटो और साइन लाते हैं। कभी-कभी परिवार या स्कूल के कागज़ भी मांगते हैं।",
        "or": "ଅଧିକାଂଶ ଲୋକ ଆଧାର, ବସତି ପ୍ରମାଣ, ଥିଲେ ପିତାଙ୍କ ଜାତି ପ୍ରମାଣପତ୍ର, ଜନ୍ମ ପ୍ରମାଣପତ୍ର, ଫଟୋ ଓ ହସ୍ତାକ୍ଷର ଆଣନ୍ତି। ବେଳେବେଳେ ପରିବାର ବା ସ୍କୁଲ୍ ରେକର୍ଡ ମଧ୍ୟ ମାଗନ୍ତି।",
    },
    "income_docs": {
        "en": "Usually Aadhaar, residence certificate, income proof like a salary slip or I T R if you have it, plus a photo and signature. They may ask for an extra declaration too.",
        "hi": "आमतौर पर आधार, रेसिडेंस सर्टिफिकेट, अगर हो तो सैलरी स्लिप या आईटीआर, फोटो और साइन। कभी-कभी एक और घोषणा भी मांग सकते हैं।",
        "or": "ସାଧାରଣତଃ ଆଧାର, ବସତି ପ୍ରମାଣପତ୍ର, ଥିଲେ ଦରମା ସ୍ଲିପ୍ ବା ଆଇଟିଆର, ଫଟୋ ଓ ହସ୍ତାକ୍ଷର। ବେଳେବେଳେ ଅତିରିକ୍ତ ଘୋଷଣା ମଧ୍ୟ ମାଗିପାରନ୍ତି।",
    },
}

_ANSWER_FINGERPRINTS: Tuple[Tuple[str, str], ...] = (
    ("income certificate is an official", "income_def"),
    ("income certificate is the official paper", "income_def"),
    ("an income certificate is an official record", "income_def"),
    ("an income certificate is the official paper that shows", "income_def"),
    ("on edistrict odisha, income of all members", "income_def"),
    ("a caste certificate is the paper that shows your caste", "caste_def"),
    ("a caste certificate proves caste identity", "caste_def"),
    ("caste certificate is proof", "caste_def"),
    ("sure — subhadra is an odisha government", "subhadra_def"),
    ("sure — subhadra is odisha's flagship", "subhadra_def"),
    ("subhadra is odisha's flagship", "subhadra_def"),
    ("subhadra is an odisha government", "subhadra_def"),
    ("age twenty-one or more and below sixty", "subhadra_elig"),
    ("not a maternity or pregnant-women", "subhadra_def"),
    ("don't have the exact fee", "fee"),
    ("does not specify exact application fees", "fee"),
    ("does not specify the exact fee", "fee"),
    ("don't have a fixed timeline", "processing"),
    ("don't have a fixed processing time", "processing"),
    ("does not promise a fixed processing time", "processing"),
    ("does not specify an exact processing time", "processing"),
    ("of course — i can help you with subhadra", "services"),
    ("i can help you with subhadra", "services"),
    ("i can help with subhadra", "services"),
    ("don't have that information with me", "nocov"),
    ("don't have knowledge about that question", "nocov"),
    ("could not find a verified answer", "nocov"),
    ("father’s caste certificate if they have it", "caste_docs"),
    ("father's caste certificate if they have it", "caste_docs"),
    ("father’s caste certificate if available", "caste_docs"),
    ("father's caste certificate if available", "caste_docs"),
    ("most people bring aadhaar, residence proof", "caste_docs"),
    ("for caste certificate, you usually need", "caste_docs"),
    ("usually aadhaar, residence proof, father’s caste", "caste_docs"),
    ("usually aadhaar, residence proof, father's caste", "caste_docs"),
    ("income-related proofs if available", "income_docs"),
    ("for income certificate, you usually need", "income_docs"),
    ("usually aadhaar, residence certificate, income proof", "income_docs"),
)


def detect_ivr_language(text: str, *, fallback: str = "en") -> str:
    """Return en | hi | or. Hinglish (roman) maps to hi for TTS/reply language."""
    t = text or ""
    if _ODIA.search(t):
        return "or"
    if _DEVANAGARI.search(t):
        return "hi"
    if _HINGLISH_CUES.search(t):
        # Roman Hinglish mixed with English → reply in Hindi-friendly voice path
        return "hi"
    fb = (fallback or "en").lower()
    return fb if fb in ("en", "hi", "or") else "en"


def normalize_multilang_query(text: str) -> Tuple[str, str]:
    """Rewrite HI/Hinglish/OR asks into English retrieval questions when possible.

    Returns (normalized_query, reason).
    """
    raw = " ".join((text or "").split()).strip()
    if not raw:
        return raw, ""
    if _NUANCED_INTENT_RE.search(raw):
        return raw, ""
    for pat, eng in _QUERY_REWRITES:
        if pat.search(raw):
            return eng, "multilang_query_rewrite"
    return raw, ""


def indian_english_polish(text: str) -> str:
    """Soften stiff brochure English into natural Indian IVR speech (TTS-friendly)."""
    s = " ".join((text or "").split()).strip()
    if not s:
        return s
    # Drop “guide / website” brochure voice — speak like a native helpline agent
    s = re.sub(r"(?i)\baccording\s+to\s+the\s+guide,?\s*", "", s)
    s = re.sub(r"(?i)\bthe\s+guide\s+mentions\s+a\s+", "There is a ", s)
    s = re.sub(r"(?i)\bthe\s+guide\s+mentions\s+", "", s)
    s = re.sub(r"(?i)\bthe\s+guide\s+(lists|says|notes)\s+", "", s)
    s = re.sub(r"(?i)\bthe\s+guide\s+does\s+not\s+(specify|promise|establish|list|provide)\b", "I don't have", s)
    s = re.sub(r"(?i)\bfrom\s+our\s+guide\b", "", s)
    s = re.sub(r"(?i)\bin\s+our\s+guide\b", "", s)
    s = re.sub(r"(?i)\bplease\s+confirm\s+with\s+the\s+relevant\s+authority\b", "please check with the concerned office", s)
    s = re.sub(r"(?i)\bcompetent\s+authority\b", "concerned office", s)
    s = re.sub(r"(?i)\bverified\s+answer\b", "information", s)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    # Capitalize sentence starts after stripping brochure leads
    parts = re.split(r"(?<=[.!?])\s+", s)
    fixed = []
    for p in parts:
        p = p.strip()
        if p and p[0].islower():
            p = p[0].upper() + p[1:]
        fixed.append(p)
    return " ".join(fixed).strip()


def reply_matches_language(text: str, *, language: str = "en") -> bool:
    """True when spoken text already uses the expected script for hi/or (or any for en)."""
    lang = (language or "en").lower().split("-")[0]
    s = text or ""
    if not s.strip():
        return False
    if lang == "hi":
        return bool(_DEVANAGARI.search(s))
    if lang == "or":
        return bool(_ODIA.search(s))
    return True


_SPECIFIC_INTENT_CUES = re.compile(
    r"(?i)(?:"
    r"आवेदन|अप्लाई|फॉर्म|प्रक्रिया|पात्र|एलिजिबल|योग्य|कौन|दस्तावे[जज़]|डॉक्यूमेंट|"
    r"बेनिफिट|लाभ|फायद|पैसे|राशि|कितन[ेा]|शुल्क|फीस|चार्ज|समय|दिन|कब|कहाँ|कहा|कैसे\s*बने|"
    r"स्टेटस|स्थिति|हेल्पलाइन|"
    r"ଆବେଦନ|ଫର୍ମ|ପ୍ରକ୍ରିୟା|ଯୋଗ୍ୟ|କିଏ|ଡକ୍ୟୁମେଣ୍ଟ|ଲାଭ|ଟଙ୍କା|କେତେ|ଫିସ୍|ସମୟ|କେବେ|କେଉଁଠି|ସ୍ଥିତି|"
    r"\b(?:apply|application|form|process|procedure|steps|eligib|who can|document|checklist|"
    r"benefit|amount|how much|fee|fees|charge|time|when|where|status|helpline|urgent|kal)\b"
    r")"
)


# Nuanced / conditional / edge-case intent dictionary (EN / HI / Hinglish / OR).
# When matched, skip generic curated overview templates so Gemini + RAG answer the exact question.
_NUANCED_INTENT_RE = re.compile(
    r"(?:"
    # Age / eligibility edge cases
    r"\b(?:age|years?|old|minor|underage|above|below|limit|umar|umr|saal|varsh)\b"
    r"|(?<!\S)उम्र|(?<!\S)साल(?!\S|ों)|(?<!\S)वर्ष|नाबालिग|ବୟସ|ବର୍ଷ"
    # Missing / lost / damaged / expired documents
    r"|\b(?:without|lost|missing|damaged|broken|stolen|duplicate|reprint|expired|bina|kho|gum|chori)\b"
    r"|बिना|खो\s*गया|गुम|चोरी|खराब|पुराना|डुप्लीकेट|नहीं\s+है|ବିନା|ହଜି|ଚୋରି|ନଷ୍ଟ|ପୁରୁଣା"
    # Updates / corrections / linking / mismatch
    r"|\b(?:address|change|update|correct|correction|modify|edit|link|unlink|mismatch|wrong|spelling|dob|pata|badal|sudhar|galat)\b"
    r"|एड्रेस|पता|चेंज|बदल|सुधार|अपडेट|लिंक|गलत|अलग|दिक्कत|जन्म\s*तिथि|ଠିକଣା|ପରିବର୍ତ୍ତନ|ସୁଧାର|ଅପଡେଟ|ଲିଙ୍କ|ଭୁଲ"
    # Status / delay / rejection / grievance
    r"|\b(?:status|track|pending|delay|late|reject|rejected|failed|complaint|stuck|urgent|nahi\s+aaya|nahi\s+mila)\b"
    r"|नहीं\s+आया|नहीं\s+मिला|रिजेक्ट|लंबित|देरी|शिकायत|समस्या|जल्दी|अर्जेंट|ସ୍ଥିତି|ରିଜେକ୍ଟ|ଅଭିଯୋଗ|ସମସ୍ୟା"
    # Conditional / exception / family / job / field verification / proxy nuances
    r"|\b(?:what\s+if|instead|alternate|already|second|another|widow|student|government\s+job|behalf|my\s+wife|kya\s+main|agar|home\s+visit|come\s+to\s+my\s+house|field\s+verif\w*|physical\s+verif\w*|officer\s+check)\b"
    r"|अगर|दूसरा|पहले\s+से|विधवा|छात्र|सरकारी\s+नौकरी|पेंशन|सालाना|कमाई|घर\s+आएंगे|वेरिफिकेशन|जांच|କଣ\s+ମୁଁ|ଯଦି"
    r")",
    re.IGNORECASE,
)


def curated_i18n_for_query(query: str, *, language: str = "en") -> Optional[str]:
    """Return a native hi/or curated answer matching the exact topic & intent."""
    lang = (language or "en").lower().split("-")[0]
    if lang not in ("hi", "or"):
        return None
    q = query or ""
    qlow = q.lower()
    # Fast exact answer for Subhadra age eligibility questions (e.g., "मेरी उम्र 10 साल है...").
    # Guard against "सालाना" (annual) matching "साल" (year) and "लाख" income amounts being read as age.
    has_subhadra = "सुभद्रा" in q or "ସୁଭଦ୍ରା" in q or "subhadra" in qlow
    _has_income_word = bool(re.search(r"सालाना|कमाई|लाख|lakh|\bincome\b", qlow))
    _has_age_cue = bool(re.search(
        r"\b(?:age|years?|old|umar|umr|saal)\b|(?<!\S)उम्र|(?<!\S)साल(?!\S|ों)|(?<!\S)वर्ष|की\s+हो\s+गई|ବୟସ|ବର୍ଷ",
        qlow,
    ))
    if has_subhadra and _has_age_cue and not _has_income_word:
        _num_map = {
            "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5,
            "छह": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11,
            "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "सोलह": 16,
            "सत्रह": 17, "अठारह": 18, "उन्नीस": 19, "बीस": 20, "पच्चीस": 25,
            "तीस": 30, "चालीस": 40, "पचास": 50,
            "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौंसठ": 64,
            "पैंसठ": 65, "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "अडसठ": 68,
            "उनहत्तर": 69, "सत्तर": 70, "इकहत्तर": 71, "बहत्तर": 72,
            "तिहत्तर": 73, "चौहत्तर": 74, "पचहत्तर": 75, "अस्सी": 80,
            # Common Odia number words from Sarvam STT
            "ପାଞ୍ଚ": 5, "ଛଅ": 6, "ସାତ": 7, "ଆଠ": 8, "ନଅ": 9, "ଦଶ": 10,
            "ଏଗାର": 11, "ବାର": 12, "ତେର": 13, "ଚଉଦ": 14, "ପନ୍ଦର": 15,
            "ଷୋହଳ": 16, "ସତର": 17, "ଅଠର": 18, "ଉଣେଇଶ": 19, "କୋଡ଼ିଏ": 20, "କୋଡିଏ": 20,
            "ଷାଠିଏ": 60, "ଏକଷଠି": 61, "ବାଷଠି": 62, "ପଞ୍ଚଷଠି": 65, "ଅଠଷଠି": 68,
            "ସତୁରୀ": 70, "ପଞ୍ଚସ୍ତରୀ": 75, "ଅଶୀ": 80,
        }
        _age = None
        _m = re.search(r"\b(\d{1,3})\b", qlow)
        if _m:
            _age = int(_m.group(1))
        else:
            for _w, _v in _num_map.items():
                if re.search(rf"(?<!\S){re.escape(_w)}(?:[.,!?।]|\s|$)", q):
                    _age = _v
                    break
        if _age is not None and (_age < 21 or _age >= 60):
            if lang == "hi":
                return (
                    f"नहीं, {_age} साल की उम्र में आप सुभद्रा योजना के लिए पात्र नहीं हैं। "
                    "यह योजना केवल 21 से 60 वर्ष से कम उम्र की ओडिशा की पात्र महिलाओं के लिए है।"
                )
            return (
                f"ନା, {_age} ବର୍ଷ ବୟସରେ ଆପଣ ସୁଭଦ୍ରା ଯୋଜନା ପାଇଁ ଯୋଗ୍ୟ ନୁହଁନ୍ତି। "
                "ଏହି ଯୋଜନା କେବଳ 21 ରୁ 60 ବର୍ଷରୁ କମ୍ ବୟସର ଓଡ଼ିଶାର ଯୋଗ୍ୟ ମହିଳାଙ୍କ ପାଇଁ।"
            )
        if _age is None and re.search(r"ସୀମା|सीमा|\blimit\b|କେତେ|कितन|what", qlow):
            return (_ANSWER_I18N.get("subhadra_elig") or {}).get(lang)
    # Fast exact answer for Subhadra without Aadhaar (HI / OR).
    _has_without = bool(re.search(r"बिना|ବିନା|\bwithout\b", qlow))
    _has_aadhaar = bool(re.search(r"आधार|ଆଧାର|\baadhaar\b|\baadhar\b", qlow))
    if has_subhadra and _has_without and _has_aadhaar:
        if lang == "hi":
            return (
                "नहीं, आधार कार्ड के बिना सुभद्रा योजना के लिए आवेदन नहीं कर सकते। "
                "आवेदन के लिए आधार कार्ड, आधार से लिंक मोबाइल नंबर और डीबीटी वाला बैंक खाता ज़रूरी है।"
            )
        return (
            "ନା, ଆଧାର କାର୍ଡ ବିନା ସୁଭଦ୍ରା ଯୋଜନା ପାଇଁ ଆବେଦନ କରିପାରିବେ ନାହିଁ। "
            "ଆବେଦନ ପାଇଁ ଆଧାର କାର୍ଡ, ଲିଙ୍କ୍ ମୋବାଇଲ୍ ନମ୍ବର ଏବଂ ଡିବିଟି ବ୍ୟାଙ୍କ ଖାତା ଦରକାର।"
        )
    # Let Gemini/RAG answer other nuanced edge-case or conditional questions directly.
    if _NUANCED_INTENT_RE.search(qlow):
        return None
    # Check Subhadra sub-intents first (never fall through to SLM/English leak)
    has_subhadra = "सुभद्रा" in q or "ସୁଭଦ୍ରା" in q or "subhadra" in qlow
    has_other_topic = any(k in qlow for k in ("caste", "income", "residence", "pan", "voter", "bonafide", "aadhaar", "aadhar")) or any(
        k in q for k in (
            "जाति", "कास्ट", "आय", "इनकम", "निवास", "रेसिडेंस", "पैन", "वोटर", "बोनाफाइड", "बोनाफाइट", "बोनाफायर", "आधार",
            "ଜାତି", "ଆୟ", "ବସତି", "ରେସିଡେନ୍ସ", "ପ୍ୟାନ", "ଭୋଟର", "ବୋନାଫାଇଡ", "ଆଧାର",
        )
    )
    if has_subhadra and re.search(r"दस्तावे[जज़]|डॉक्यूमेंट|ଡକ୍ୟୁମେଣ୍ଟ|\b(?:document|documents|checklist)\b", qlow) and not has_other_topic:
        return (_ANSWER_I18N.get("subhadra_docs") or {}).get(lang)
    if has_subhadra and re.search(r"पात्र|एलिजिबल|एलिजिबिलिटी|योग्य|योग्यता|कौन\s+आवेदन|कौन\s+कर|ଯୋଗ୍ୟ|କିଏ\s+ଆବେଦନ|\b(?:eligib|who can|who may)\b", qlow) and not has_other_topic:
        return (_ANSWER_I18N.get("subhadra_elig") or {}).get(lang)
    if has_subhadra and re.search(r"बेनिफिट|लाभ|फायद|ପଇସା|ଟଙ୍କା|ଲାଭ|\b(?:benefit|benefits|amount|how much)\b", qlow) and not has_other_topic:
        return (_ANSWER_I18N.get("subhadra_benefits") or {}).get(lang)
    if has_subhadra and re.search(r"आवेदन|अप्लाई|फॉर्म|ଆବେଦନ|ଫର୍ମ|\b(?:apply|application|form)\b", qlow) and not has_other_topic:
        return (_ANSWER_I18N.get("subhadra_apply") or {}).get(lang)
    if _SPECIFIC_INTENT_CUES.search(q):
        return None
    key = None
    if has_subhadra:
        key = "subhadra_def"
    elif "जाति" in q or "ଜାତି" in q or "caste" in qlow:
        key = "caste_def"
    elif "आय" in q or "ଆୟ" in q or "income" in qlow:
        key = "income_def"
    elif re.search(r"(?i)\bservices?\b|क्या मदद|କଣ ସେବା|what can you", q):
        key = "services"
    if not key:
        return None
    return (_ANSWER_I18N.get(key) or {}).get(lang)


def localize_spoken_answer(text: str, *, language: str = "en") -> str:
    """Localize known curated answers into native hi/or, or polish Indian English.

    English curated catalog / structured KB is authoritative — never replace EN
    text with stale fingerprint "en" strings.
    """
    lang = (language or "en").lower()
    if lang == "en":
        return indian_english_polish(text)
    low = (text or "").lower()
    for needle, key in _ANSWER_FINGERPRINTS:
        if needle in low:
            localized = (_ANSWER_I18N.get(key) or {}).get(lang)
            if localized:
                offer_markers = (
                    "if you want, i can transfer",
                    "if you would like, say yes",
                    "press 9",
                    "हाँ बोल",
                    "ହଁ କୁହ",
                )
                if any(m in low for m in offer_markers) and key not in ("nocov", "fee", "processing"):
                    from services.knowledge.answer_grounding import agent_transfer_offer

                    return f"{localized} {agent_transfer_offer(language=lang)}".strip()
                return localized
    if lang in ("hi", "or"):
        # Soft fallback polish even when no fingerprint matched
        return indian_english_polish(text)
    return text


def pick_curated_answer(entry: dict, *, language: str = "en") -> str:
    """Prefer language-specific curated answer fields when present."""
    lang = (language or "en").lower()
    if lang == "hi":
        for k in ("answer_hi", "answer_hinglish", "answer"):
            v = str(entry.get(k) or "").strip()
            if v:
                return v
    if lang == "or":
        for k in ("answer_or", "answer_odia", "answer"):
            v = str(entry.get(k) or "").strip()
            if v:
                return v
    return str(entry.get("answer") or "").strip()


_RETRIEVAL_XLAT_CLIENT = None


async def translate_query_for_retrieval(query: str, *, language: str = "en") -> str:
    """Translate nuanced Odia/Hindi queries to concise English for vector KB retrieval only.

    Returns the original query unchanged for English, missing API keys, or any error/timeout.
    Caller-facing replies must still be generated strictly in `language`.
    """
    raw = (query or "").strip()
    if not raw or not (_ODIA.search(raw) or _DEVANAGARI.search(raw)):
        return raw
    import os
    import httpx

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return raw

    global _RETRIEVAL_XLAT_CLIENT
    if _RETRIEVAL_XLAT_CLIENT is None or _RETRIEVAL_XLAT_CLIENT.is_closed:
        _RETRIEVAL_XLAT_CLIENT = httpx.AsyncClient(
            timeout=1.8,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    try:
        resp = await _RETRIEVAL_XLAT_CLIENT.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "google/gemini-2.5-flash-lite",
                "temperature": 0.0,
                "max_tokens": 48,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the caller's question into one concise English search query. "
                            "Preserve all details (age, income, lost/missing doc, mismatch, verification). "
                            "Return ONLY the English query, no explanation."
                        ),
                    },
                    {"role": "user", "content": raw},
                ],
            },
        )
        resp.raise_for_status()
        out = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        return out if out and len(out) >= 4 else raw
    except Exception:
        return raw
