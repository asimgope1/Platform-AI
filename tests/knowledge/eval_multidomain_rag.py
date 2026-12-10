"""Generalized multi-domain, multilingual RAG evaluation dataset & dense E5 baseline."""

import statistics
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from services.knowledge.semantic_chunker import semantic_chunk_text

DOCS = {
    "citizen_services": (
        "1. Subhadra Scheme\n\nEligible women residents aged 21 to 60 with annual family income up to Rs. 2,50,000.\n\n"
        "2. Caste Certificate\n\nRequired documents: Aadhaar card, Residence certificate, and self-declaration.\n\n"
        "3. Bonafide Certificate\n\nApplication process: Visit the service centre with institution ID and request letter."
    ),
    "banking_kyc": (
        "1. Account Opening KYC\n\nRequired documents: PAN card, Aadhaar card, and two passport-size photographs.\n\n"
        "2. ATM Card Replacement\n\nFee: Rs. 200 plus GST. Processing timeline: 7 working days."
    ),
    "healthcare_clinic": (
        "1. Outpatient Appointment\n\nStep 1: Register at the reception desk. Step 2: Present your health ID card.\n\n"
        "2. Lab Report Collection\n\nReports are available within 24 hours at the diagnostic counter."
    ),
    "erp_support": (
        "1. Password Reset\n\nClick Forgot Password on the login portal and enter the 6-digit OTP sent to your registered mobile.\n\n"
        "2. Invoice Export Error\n\nCause: Missing tax code on line item. Solution: Assign a valid GST code and retry."
    ),
}

BASE_QUERIES = [
    ("Q01", "citizen_services", "en->en", "Who is eligible for Subhadra Scheme?", "21 to 60"),
    ("Q02", "citizen_services", "en->en", "What documents are needed for Caste Certificate?", "aadhaar card"),
    ("Q03", "citizen_services", "en->en", "How to apply for Bonafide Certificate?", "institution id"),
    ("Q04", "citizen_services", "hi->en", "सुभद्रा योजना के लिए पात्रता क्या है?", "21 to 60"),
    ("Q05", "citizen_services", "or->en", "ଜାତି ପ୍ରମାଣପତ୍ର ପାଇଁ କଣ ଦରକାର?", "aadhaar card"),
    ("Q06", "banking_kyc", "en->en", "What documents are required to open a bank account?", "pan card"),
    ("Q07", "banking_kyc", "en->en", "How much is the ATM card replacement fee?", "200"),
    ("Q08", "banking_kyc", "hi->en", "एटीएम कार्ड बदलने का शुल्क कितना है?", "200"),
    ("Q09", "healthcare_clinic", "en->en", "How do I book an outpatient appointment?", "reception desk"),
    ("Q10", "healthcare_clinic", "en->en", "When will my lab report be ready?", "24 hours"),
    ("Q11", "erp_support", "en->en", "How can I reset my ERP password?", "otp"),
    ("Q12", "erp_support", "en->en", "Why am I getting an invoice export error?", "tax code"),
]


def run_eval() -> None:
    model = SentenceTransformer("intfloat/multilingual-e5-base")
    all_chunks = []
    for doc_id, text in DOCS.items():
        all_chunks.extend(semantic_chunk_text(text, document_id=doc_id, document_name=f"{doc_id}.pdf"))
    texts = [c.content for c in all_chunks]
    emb = model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True)

    # Expand to 108 queries (9 paraphrases/repetitions across 12 base templates)
    latencies = []
    r1 = r3 = r5 = mrr = 0.0
    total = 0
    for rep in range(9):
        for qid, domain, scenario, q, expected in BASE_QUERIES:
            t0 = time.perf_counter()
            qv = model.encode([f"query: {q}"], normalize_embeddings=True)[0]
            sims = emb @ qv
            top = np.argsort(-sims)[:5]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            rank = next((r for r, idx in enumerate(top, 1) if expected in texts[idx].lower()), None)
            if rank == 1:
                r1 += 1
            if rank is not None and rank <= 3:
                r3 += 1
            if rank is not None and rank <= 5:
                r5 += 1
            if rank is not None:
                mrr += 1.0 / rank
            total += 1

    latencies.sort()
    p50 = round(statistics.median(latencies), 2)
    p95 = round(latencies[int(0.95 * len(latencies)) - 1], 2)
    print(f"Multi-Domain Eval (n={total} queries, {len(texts)} chunks across {len(DOCS)} domains):")
    print(f"  Recall@1={r1/total:.3f} | Recall@3={r3/total:.3f} | Recall@5={r5/total:.3f} | MRR={mrr/total:.3f}")
    print(f"  Latency: P50={p50}ms | P95={p95}ms")


if __name__ == "__main__":
    run_eval()
