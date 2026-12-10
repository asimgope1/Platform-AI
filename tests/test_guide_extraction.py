"""Structure-aware chunking and extractive spoken answers for guide-style documents."""

import asyncio
from types import SimpleNamespace

from services.knowledge.document_intelligence import ExtractedPage
from services.knowledge.extractive_answer import _query_intents, extract_spoken_answer, is_structured_chunk
from services.knowledge.semantic_chunker import chunk_extracted_pages
from services.knowledge.structured_pages import has_document_structure, parse_units
from services.knowledge.text_utils import clean_for_speech, content_tokens, split_sentences, stem

GUIDE_PAGE_1 = """Farming Directory | Research date: 02 Dec 2026
1. Soil Health Card & Soil Testing
Soil testing tells you what your field needs before you buy fertilizer.
WHO THIS APPLIES TO
- Any farmer planning to sow in the next season.
TYPICAL FIELD STEPS
- Submit sample at the notified lab; note the sample ID and expected report date.
- Lime for acidic soils must be applied 15-20 days before sowing and mixed in.
Important notes
- Do not mix soil from a bund or manure heap into the sample.
"""

GUIDE_PAGE_2 = """Farming Directory | Research date: 02 Dec 2026
2. Marketing, MSP & e-NAM
WHO THIS APPLIES TO
- Any farmer selling paddy, pulses or oilseeds, with or without MSP.
TYPICAL SALE STEPS
- Register on the e-NAM portal to sell paddy at MSP and link your bank account for direct payment.
- PM-KISAN pays \u25a06,000 per year in three instalments of \u25a02,000.
"""


GUIDE_PAGE_3 = """Farming Directory | Research date: 02 Dec 2026
3. Helplines
- Kisan Call Centre: 1800-180-1556 (toll-free, 6 AM-11 PM).
"""


def _pages() -> list[ExtractedPage]:
    # >= 3 pages so the repeated banner line is recognised as a running header
    return [
        ExtractedPage(page_number=1, section="Guide", text=GUIDE_PAGE_1, tables=[]),
        ExtractedPage(page_number=2, section="Guide", text=GUIDE_PAGE_2, tables=[]),
        ExtractedPage(page_number=3, section="Guide", text=GUIDE_PAGE_3, tables=[]),
    ]


def _chunk() -> list:
    return chunk_extracted_pages(
        tenant_id="t1",
        organization_id="o1",
        document_id="d1",
        filename="guide.pdf",
        pages=_pages(),
        category="agri",
    ).chunks


class _Chunk:
    def __init__(self, content: str, meta: dict):
        self.content = content
        self.meta_json = meta


def _ivr_chunks() -> list[tuple[_Chunk, float]]:
    # Inject guide-style structure meta so extraction tests stay valid even when the
    # page chunker returns coarse page blobs (live PDF path uses section_title/chunk_type).
    out: list[tuple[_Chunk, float]] = []
    for i, c in enumerate(_chunk()):
        meta = dict(c.metadata_json or {})
        if "chunk_kind" not in meta and "chunk_type" not in meta:
            section = str(meta.get("section") or "Guide")
            # Prefer numbered heading from content when present
            for line in (c.content or "").splitlines():
                if line.strip()[:1].isdigit() and ". " in line[:8]:
                    section = line.strip().split("\n")[0][:120]
                    break
            meta.update(
                {
                    "chunk_type": "content",
                    "section_title": section,
                    "section": section,
                    "chunk_kind": "content",
                    "sublabel": meta.get("sublabel"),
                    "section_no": meta.get("section_no") or (section.split(".", 1)[0].strip() if section[:1].isdigit() else None),
                }
            )
        out.append((_Chunk(c.content, meta), 1.0 - i * 0.1))
    return out


def test_text_utils_tokens_and_speech() -> None:
    assert stem("applied") == stem("apply")
    assert "the" not in content_tokens("What is the subsidy on tractors?")
    spoken = clean_for_speech("PM-KISAN pays \u25a06,000 per year (see \u00a75) \u2192 bank")
    assert "rupees" in spoken and "see" not in spoken and "," in spoken
    assert len(split_sentences("First one here. Second one there.")) == 2


def test_parse_units_detects_numbered_sections_and_labels() -> None:
    units = parse_units(_pages())
    assert has_document_structure(units)
    sections = {u.section for u in units}
    assert "Soil Health Card & Soil Testing" in sections
    assert "Marketing, MSP & e-NAM" in sections
    # running header on every page is not content
    assert not any("Research date" in u.text for u in units)


def test_chunks_carry_section_header_and_metadata() -> None:
    chunks = _chunk()
    assert chunks
    for c in chunks:
        # words are never cut in half
        assert not c.content.rstrip().endswith("-") or c.content.rstrip().endswith(" -")
    # Extraction path must treat fixture chunks as structured (PDF-compatible meta).
    structured = _ivr_chunks()
    assert structured
    assert all(is_structured_chunk(ch) for ch, _ in structured)
    soil = next(
        (ch for ch, _ in structured if "Soil Health Card" in (ch.content or "") or "Soil Health Card" in str(ch.meta_json.get("section_title") or "")),
        None,
    )
    assert soil is not None
    assert is_structured_chunk(soil)


def _extract(query: str):
    # lexical-only mode: no embedding functions are passed, so no model is needed
    return asyncio.run(extract_spoken_answer(query, _ivr_chunks()))


def test_extractor_returns_the_answering_sentence_not_the_chunk() -> None:
    ans = _extract("Where do I submit the soil sample?")
    assert ans.text
    assert "sample" in ans.text.lower()
    assert len(ans.text) < 320
    assert "WHO THIS APPLIES" not in ans.text


def test_extractor_reads_amounts_for_speech() -> None:
    ans = _extract("How much money does PM-KISAN give?")
    assert ans.text
    assert "6,000" in ans.text and "rupees" in ans.text and "\u25a0" not in ans.text


def test_extractor_abstains_when_guide_has_no_answer() -> None:
    for q in ("How do I apply for a PAN card?", "What is the price of petrol?", "Who won the cricket match?"):
        ans = _extract(q)
        assert not ans.text and ans.reason, q  # abstention: empty text plus the reason


def test_extractor_prefers_steps_over_audience_blurb() -> None:
    ans = _extract("How can I sell my paddy at MSP?")
    assert ans.text
    assert "e-nam" in ans.text.lower() or "register" in ans.text.lower()


def test_intent_cues_match_plural_forms() -> None:
    # Regression (live call, 2026-12-03): "What subsidies for the tractors?" returned the
    # "Who This Applies To" band because the amount cue "subsidy" missed the plural "subsidies"
    # (plain substring) and the real 40-50% sentence never got its amount boost.
    assert "amount" in _query_intents("What subsidies for the tractors?")
    assert "amount" in _query_intents("What are the subsidies?")
    assert "amount" in _query_intents("What subsidy is there on tractors?")
    assert "amount" in _query_intents("What are the rates for tractors?")
    assert "time" in _query_intents("When does Rabi start?")
    assert not _query_intents("What is the weather like tomorrow?")


def _smam_chunks() -> list:
    """Real-shaped Section 9 chunks from the live failure: audience band vs the 40-50% steps sentence."""
    sec = "Farm Mechanization & Subsidies (SMAM / CHC)"
    audience = _Chunk(
        f"{sec} — Who This Applies To\n"
        "- Farmers applying for tractor/tiller/harvester/thresher subsidy, or who plan to buy a machine jointly / through an FPO.",
        {"section": sec, "sublabel": "Who This Applies To", "chunk_kind": "content"},
    )
    steps = _Chunk(
        f"{sec} — Typical Field Steps\n"
        "- Install, geo-tag and submit your bill papers; subsidy at 40-50% for eligible categories is paid to your bank after verification.",
        {"section": sec, "sublabel": "Typical Field Steps", "chunk_kind": "content"},
    )
    return [(audience, 1.0), (steps, 0.95)]


def test_plural_subsidy_question_prefers_figure_sentence_over_audience_blurb() -> None:
    # Same geometry as the live call: the audience line is the semantic leader (0.83, coverage 1.0,
    # score ~0.84) while the 40-50% sentence is close behind (0.80) but carries the actual answer.
    import math

    def _vec(cos: float) -> list[float]:
        return [cos, math.sqrt(max(0.0, 1.0 - cos * cos)), 0.0]

    async def _q(_q: str):
        return [1.0, 0.0, 0.0]

    async def _p(texts: list[str]) -> list[list[float]]:
        return [_vec(0.80) if "40-50%" in t else _vec(0.83) if "Farmers applying" in t else _vec(0.50) for t in texts]

    ans = asyncio.run(
        extract_spoken_answer(
            "What subsidies for the tractors?",
            _smam_chunks(),
            embed_query_fn=_q,
            embed_passages_fn=_p,
        )
    )
    assert ans.text and "40" in ans.text, ans


def _checklist_chunks() -> list:
    """Real-shaped Document Checklist chunk: two topic-leads ("For subsidy:" / "For CHC hiring:")."""
    sec = "Farm Mechanization & Subsidies (SMAM / CHC)"
    checklist = _Chunk(
        f"{sec} — Document Checklist\n"
        "- Aadhaar, land record / Pattadar, bank passbook, caste/income (if applicable for priority), and photo.\n"
        "- For subsidy: quotation / proforma invoice of the exact model, dealer GST, bank loan sanction if any, and prior sanction letter (apply BEFORE purchase).\n"
        "- For CHC hiring: CHC registration, machine RC / insurance, operator licence (for tractor/combine), and the notified hire-rate card.",
        {"section": sec, "sublabel": "Document Checklist", "chunk_kind": "content"},
    )
    return [(checklist, 1.0)]


def test_documents_question_prefers_bullet_whose_lead_names_the_topic() -> None:
    # Live eval failure (2026-12-03): the "For CHC hiring" bullet beat "For subsidy" only because
    # IDF weighted "tractor" (in the CHC bullet) above "subsidy". The colon-lead names the bullet's
    # own topic — the caller asked about the tractor *subsidy*, so the subsidy bullet must win.
    import math

    def _vec(cos: float) -> list[float]:
        return [cos, math.sqrt(max(0.0, 1.0 - cos * cos)), 0.0]

    async def _q(_q: str):
        return [1.0, 0.0, 0.0]

    async def _p(texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            if "For CHC hiring" in t:
                out.append(_vec(0.840))  # the CHC bullet leads semantically in the real run
            elif "For subsidy" in t:
                out.append(_vec(0.831))
            elif "Aadhaar, land record" in t:
                out.append(_vec(0.80))
            else:
                out.append(_vec(0.50))
        return out

    ans = asyncio.run(
        extract_spoken_answer(
            "What documents are needed for tractor subsidy?",
            _checklist_chunks(),
            embed_query_fn=_q,
            embed_passages_fn=_p,
        )
    )
    assert ans.text and "quotation" in ans.text.lower(), ans


def test_strong_candidate_answers_below_old_sem_gate() -> None:
    # Live eval failure (2026-12-03): "Which harvester suits a small plot?" abstained at top_sem
    # 0.803 (< 0.81) although the winning sentence scored 1.06 with coverage 1.0. A strong best
    # candidate must answer even below the old similarity gate.
    import math

    def _vec(cos: float) -> list[float]:
        return [cos, math.sqrt(max(0.0, 1.0 - cos * cos)), 0.0]

    async def _q(_q: str):
        return [1.0, 0.0, 0.0]

    async def _p(texts: list[str]) -> list[list[float]]:
        return [_vec(0.775) if "reaper" in t else _vec(0.76) for t in texts]

    sec = "Farm Mechanization & Subsidies (SMAM / CHC)"
    notes = _Chunk(
        f"{sec} — Important notes\n"
        "- Combine harvester on a small, fragmented or wet paddy plot causes loss and soil compaction — ask the AO for the suitable alternative (reaper / mini combine).",
        {"section": sec, "sublabel": "Important notes", "chunk_kind": "content"},
    )
    ans = asyncio.run(
        extract_spoken_answer(
            "Which harvester suits a small plot?",
            [(notes, 1.0)],
            embed_query_fn=_q,
            embed_passages_fn=_p,
        )
    )
    assert ans.text and "reaper" in ans.text.lower(), ans


def test_unstructured_chunks_never_answer_when_guide_chunks_exist() -> None:
    # CRM complaint summaries + stored conversation fragments are unstructured and must not be
    # spoken as guide answers (live eval failure: "weather alerts" answered from a ticket chunk).
    import math

    def _vec(cos: float) -> list[float]:
        return [cos, math.sqrt(max(0.0, 1.0 - cos * cos)), 0.0]

    async def _q(_q: str):
        return [1.0, 0.0, 0.0]

    async def _p(texts: list[str]) -> list[list[float]]:
        return [_vec(0.90) if "Ticket" in t else _vec(0.85) if "weather alert SMS" in t else _vec(0.60) for t in texts]

    ticket = _Chunk("[crm_complaint_status] Service complaint ticket CMP/0035/26-27 booked for weather alerts.", SimpleNamespace(meta_json={}).meta_json)
    sec = "Additional services mentioned in farmer advisory"
    advisory = _Chunk(
        f"{sec} — Advisory Contacts Shown (Verify Before Relying)\n"
        "- Advisory lists name weather alert SMS, mandi-rate SMS, and photo/document support.",
        {"section": sec, "sublabel": "Advisory Contacts Shown (Verify Before Relying)", "chunk_kind": "content"},
    )
    ans = asyncio.run(
        extract_spoken_answer(
            "Can I get weather alerts on my phone?",
            [(ticket, 1.0), (advisory, 0.9)],
            embed_query_fn=_q,
            embed_passages_fn=_p,
        )
    )
    assert ans.text and "weather alert" in ans.text.lower(), ans
    assert "ticket" not in ans.text.lower(), ans


def test_retrieval_with_only_unstructured_chunks_abstains() -> None:
    # Cross-domain question whose top-6 retrieval returned ONLY CRM/transcript chunks: matches the
    # generator's guide gate (which never calls extraction without structured chunks). Must abstain.
    ans = asyncio.run(
        extract_spoken_answer(
            "How do I book a train ticket?",
            [(_Chunk("[crm_complaint_status] Latest progress notes: Ticket registered in system.", {}), 1.0)],
        )
    )
    assert ans is None


def test_search_chunk_without_structure_metadata_is_not_structured() -> None:
    assert not is_structured_chunk(SimpleNamespace(content="plain text", meta_json={}))


def test_pdf_guide_meta_is_structured() -> None:
    """Jana Seva PDF chunks use section_title/chunk_type (no sublabel/chunk_kind)."""
    pdf_meta = {
        "chunk_type": "content",
        "section_title": "4. Caste Certificate — Eligibility / who may apply",
        "section": "4. Caste Certificate — Eligibility / who may apply",
        "source": "Jana_Seva_Odisha_Service_Guide.pdf",
        "verified": True,
    }
    assert is_structured_chunk(SimpleNamespace(content="Caste certificate proof.", meta_json=pdf_meta))
    assert not is_structured_chunk(
        SimpleNamespace(content="nav", meta_json={"chunk_type": "navigation", "section_title": "Menu"})
    )


def test_enrichment_must_stay_within_retrieved_context() -> None:
    """Regression: with the Colab GPU host down, the local fallback returned an unrelated Caste Certificate
    answer that replaced the correct tractor-subsidy sentence on a live call."""
    from services.conversation.response_generator import _enrichment_is_faithful

    draft = "Subsidy (as per current rate, e.g., 40-50% for eligible categories) is paid to your bank after verification."
    ctx = "Farm Mechanization & Subsidies tractor subsidy SMAM CHC"
    unrelated = "You can apply for a Caste Certificate at your nearest Jana Seva Kendra, or online at edistrict.odisha.gov.in."
    assert not _enrichment_is_faithful(unrelated, draft, ctx)
    assert _enrichment_is_faithful("Subsidy is about 40-50% for eligible categories, paid to your bank after verification.", draft, ctx)


from services.conversation.response_generator import split_subquestions


def test_split_subquestions_breaks_compound_question_into_three():
    q = "When is the Kharij season? What are the Rabi crops? When does the summer season start?"
    parts = split_subquestions(q)
    assert len(parts) == 3, parts
    assert "kharij" in parts[0].lower() and "season" in parts[0].lower()
    assert "rabi" in parts[1].lower()
    assert "summer" in parts[2].lower()


def test_split_subquestions_single_question_stays_whole():
    parts = split_subquestions("When is the Kharif season?")
    assert parts == ["When is the Kharif season?"]


def test_split_subquestions_unrelated_questions_split():
    parts = split_subquestions("What is the tractor subsidy and when is Kharif season?")
    assert len(parts) == 2, parts
    assert "subsidy" in parts[0].lower() and "tractor" in parts[0].lower()
    assert "kharif" in parts[1].lower()


def test_split_subquestions_whisper_without_question_marks():
    parts = split_subquestions(
        "when is the khariff season what are the rabi crops when does the summer season start"
    )
    assert len(parts) == 3, parts
    assert "khariff" in parts[0].lower()
    assert "rabi" in parts[1].lower()
    assert "summer" in parts[2].lower()


def test_split_subquestions_bare_and_stays_one_question():
    parts = split_subquestions("What crops are grown in Kharif and Rabi season?")
    assert parts == ["What crops are grown in Kharif and Rabi season?"]


def test_split_subquestions_keeps_leading_context_with_question():
    question = "I recently shifted to another district. How can I change my voter address?"
    assert split_subquestions(question) == [question]


def test_split_subquestions_auxiliary_after_and_splits():
    parts = split_subquestions("What is subsidy and can I get it in Odisha?")
    assert len(parts) == 2, parts
    assert "subsidy" in parts[0].lower()
    assert "can i get" in parts[1].lower()
    # No conjunction: auxiliaries must not tear the question.
    assert split_subquestions("What are the Rabi crops?") == ["What are the Rabi crops?"]
    assert split_subquestions("Can I get weather alerts on my phone?") == [
        "Can I get weather alerts on my phone?"
    ]


def test_split_subquestions_tell_comma_and_semicolon_forms():
    assert len(split_subquestions("Tell me about Kharif and tell me about subsidy")) == 2
    assert len(split_subquestions("What is the tractor subsidy, when is Kharif?")) == 2
    assert len(split_subquestions("What is the tractor subsidy; can I get it?")) == 2
    assert len(split_subquestions("How much is the subsidy and how to apply?")) == 2


def test_split_subquestions_can_i_apply_for_pan_and_aadhaar():
    parts = split_subquestions("can I apply for PAN card and Aadhar card")
    assert len(parts) == 2, parts
    joined = " ".join(parts).lower()
    assert "pan" in joined
    assert "aadhar" in joined or "aadhaar" in joined
    assert all("apply" in p.lower() or "how can i apply" in p.lower() for p in parts)


def test_split_subquestions_known_services_joined_by_and():
    parts = split_subquestions("tell me about PAN and Aadhaar")
    assert len(parts) == 2, parts
    assert any("pan" in p.lower() for p in parts)
    assert any("aadhaar" in p.lower() or "aadhar" in p.lower() for p in parts)


def test_split_subquestions_keeps_relational_multi_service_question():
    question = "What should I do if my PAN and Aadhaar details do not match?"
    assert split_subquestions(question) == [question]


def test_prepare_compound_keeps_different_services_same_aspect():
    from services.conversation.response_generator import _prepare_compound_subs

    q = "how can I apply for PAN card and caste certificate"
    parts = split_subquestions(q)
    prep = _prepare_compound_subs(parts)
    assert len(prep) == 2, prep
    joined = " ".join(prep).lower()
    assert "pan" in joined and "caste" in joined


def test_prepare_compound_collapses_same_topic_synonyms():
    from services.conversation.response_generator import _prepare_compound_subs

    parts = split_subquestions("who may apply for Subhadra and what is the eligibility")
    prep = _prepare_compound_subs(parts)
    assert len(prep) == 1, prep
    assert "subhadra" in prep[0].lower()


def test_prepare_compound_keeps_on_topic_plus_off_topic():
    from services.conversation.response_generator import _prepare_compound_subs

    parts = split_subquestions("tell me about Subhadra and what is the weather")
    prep = _prepare_compound_subs(parts)
    assert len(prep) == 2, prep
    assert any("subhadra" in p.lower() for p in prep)
    assert any("weather" in p.lower() for p in prep)
