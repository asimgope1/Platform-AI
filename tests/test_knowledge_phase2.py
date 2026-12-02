"""Phase 2 tests for document extraction, OCR fallback, classification & structured facts."""

import io
import zipfile

from services.knowledge.document_intelligence import (
    classify_document,
    detect_document_language,
    extract_document_pages,
    run_document_intelligence,
)


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    p_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    t_xml = ""
    if table_rows:
        trs = "".join(
            "<w:tr>" + "".join(f"<w:tc><w:p><w:r><w:t>{c}</w:t></w:r></w:p></w:tc>" for c in r) + "</w:tr>"
            for r in table_rows
        )
        t_xml = f"<w:tbl>{trs}</w:tbl>"
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}{t_xml}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def test_html_extraction_strips_nav_and_preserves_tables_and_links() -> None:
    html = b"""
    <html><head><script>bad()</script></head><body>
    <nav>Skip menu</nav>
    <h1>Income Certificate Guide</h1>
    <p>Apply online at https://edistrict.odisha.gov.in within 15 working days.</p>
    <table><tr><th>Fee</th><th>Amount</th></tr><tr><td>Govt Fee</td><td>Rs. 0</td></tr></table>
    <a href="https://edistrict.odisha.gov.in">Portal</a>
    </body></html>
    """
    pages = extract_document_pages("income.html", html)
    assert len(pages) == 1
    assert "Skip menu" not in pages[0].text
    assert "bad()" not in pages[0].text
    assert pages[0].tables == [[["Fee", "Amount"], ["Govt Fee", "Rs. 0"]]]
    assert "https://edistrict.odisha.gov.in" in pages[0].links


def test_docx_extraction_preserves_paragraphs_and_tables() -> None:
    raw = _make_docx_bytes(
        ["Caste Certificate", "Required documents: Aadhaar card and RoR land record."],
        table_rows=[["Category", "Fee"], ["SC/ST", "Rs. 0"]],
    )
    res = run_document_intelligence("caste.docx", raw)
    assert res["classification"]["service_code"] == "caste_certificate"
    assert res["pages"][0]["tables"] == [[["Category", "Fee"], ["SC/ST", "Rs. 0"]]]
    assert any(f["field_type"] == "required_documents" and f["page_number"] == 1 for f in res["structured_facts"])


def test_multilingual_detection_and_low_confidence_classification() -> None:
    assert detect_document_language("आय प्रमाण पत्र के लिए आधार कार्ड आवश्यक है।") == "hi"
    assert detect_document_language("ଆୟ ପ୍ରମାଣପତ୍ର ପାଇଁ ଆଧାର କାର୍ଡ ଆବଶ୍ୟକ।") == "or"
    assert detect_document_language("Income Certificate requires Aadhaar. आय प्रमाण पत्र आवश्यक है।") == "mixed"

    unknown_res = run_document_intelligence("notes.txt", b"Random meeting notes without any service.")
    assert unknown_res["classification"]["requires_confirmation"] is True
    assert unknown_res["classification"]["service_code"] is None


def test_scanned_pdf_ocr_fallback_does_not_crash() -> None:
    # Minimal valid 1-page blank PDF (triggers ocr_required=True and graceful fallback)
    blank_pdf = (
        b"%PDF-1.4\n1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
        b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer<< /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF"
    )
    pages = extract_document_pages("scanned.pdf", blank_pdf)
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].ocr_required is True
