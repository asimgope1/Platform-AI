"""Phase 2: Document Extraction, OCR, Classification & Structured Fact Extraction."""

from __future__ import annotations

import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional


@dataclass
class ExtractedPage:
    page_number: int
    section: str
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    ocr_required: bool = False
    ocr_applied: bool = False
    ocr_error: Optional[str] = None


@dataclass
class ClassificationResult:
    service_name: Optional[str]
    service_code: Optional[str]
    department: Optional[str]
    document_type: str
    language: str
    version_or_date: Optional[str]
    confidence: float
    requires_confirmation: bool


@dataclass
class StructuredFact:
    field_type: str
    value: str
    source_document: str
    page_number: int
    section: str
    confidence: float
    evidence: str
    verification_status: str = "pending"


class _CleanHTMLParser(HTMLParser):
    """Extract headings, paragraphs, tables, and links while stripping nav/script/style."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_heading = False
        self._in_cell = False
        self._in_row = False
        self._cur_text: list[str] = []
        self._cur_row: list[str] = []
        self._cur_table: list[list[str]] = []
        self.headings: list[str] = []
        self.paragraphs: list[str] = []
        self.tables: list[list[list[str]]] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "nav", "noscript"):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t in ("h1", "h2", "h3", "h4"):
            self._in_heading = True
            self._cur_text = []
        elif t == "table":
            self._cur_table = []
        elif t == "tr":
            self._in_row = True
            self._cur_row = []
        elif t in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cur_text = []
        elif t == "a":
            for k, v in attrs:
                if k == "href" and v and v.startswith(("http://", "https://")):
                    self.links.append(v)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "nav", "noscript") and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if t in ("h1", "h2", "h3", "h4") and self._in_heading:
            txt = " ".join("".join(self._cur_text).split())
            if txt:
                self.headings.append(txt)
                self.paragraphs.append(txt)
            self._in_heading = False
            self._cur_text = []
        elif t in ("td", "th") and self._in_cell:
            self._cur_row.append(" ".join("".join(self._cur_text).split()))
            self._in_cell = False
            self._cur_text = []
        elif t == "tr" and self._in_row:
            if any(self._cur_row):
                self._cur_table.append(self._cur_row)
            self._in_row = False
        elif t == "table" and self._cur_table:
            self.tables.append(self._cur_table)
            self._cur_table = []
        elif t in ("p", "li", "div"):
            txt = " ".join("".join(self._cur_text).split())
            if txt:
                self.paragraphs.append(txt)
            self._cur_text = []

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._cur_text.append(data)


def _try_ocr_bytes(image_bytes: bytes, lang: str = "eng+hin+ori") -> tuple[str, Optional[str]]:
    """Attempt OCR via pytesseract if installed; return (text, error)."""
    try:
        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(img, lang=lang)
        return text.strip(), None
    except Exception as exc:
        return "", str(exc)


def extract_document_pages(filename: str, raw_bytes: bytes) -> list[ExtractedPage]:
    """Extract page-by-page structured content for PDF, DOCX, HTML, and TXT."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[ExtractedPage] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            ocr_req = len(text) < 30
            ocr_applied = False
            ocr_err = None
            if ocr_req:
                # Attempt OCR on embedded images if available
                try:
                    imgs = getattr(page, "images", []) or []
                    if imgs:
                        ocr_txt, ocr_err = _try_ocr_bytes(imgs[0].data)
                        if ocr_txt:
                            text = ocr_txt
                            ocr_applied = True
                    else:
                        ocr_err = "No embedded raster image or tesseract unavailable"
                except Exception as exc:
                    ocr_err = str(exc)
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "General")
            pages.append(
                ExtractedPage(
                    page_number=idx,
                    section=first_line[:80],
                    text=text,
                    ocr_required=ocr_req,
                    ocr_applied=ocr_applied,
                    ocr_error=ocr_err,
                )
            )
        return pages

    if ext == ".docx":
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        paras: list[str] = []
        for p in root.findall(".//w:body/w:p", ns):
            txt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
            if txt:
                paras.append(txt)
        tables: list[list[list[str]]] = []
        for tbl in root.findall(".//w:body/w:tbl", ns):
            rows: list[list[str]] = []
            for tr in tbl.findall(".//w:tr", ns):
                row = [
                    "".join(t.text or "" for t in tc.findall(".//w:t", ns)).strip()
                    for tc in tr.findall(".//w:tc", ns)
                ]
                if any(row):
                    rows.append(row)
            if rows:
                tables.append(rows)
        heading = paras[0][:80] if paras else "Document"
        return [ExtractedPage(page_number=1, section=heading, text="\n".join(paras), tables=tables)]

    if ext in (".html", ".htm"):
        parser = _CleanHTMLParser()
        parser.feed(raw_bytes.decode("utf-8", errors="replace"))
        heading = parser.headings[0][:80] if parser.headings else "HTML Document"
        return [
            ExtractedPage(
                page_number=1,
                section=heading,
                text="\n".join(parser.paragraphs),
                tables=parser.tables,
                links=parser.links,
            )
        ]

    # TXT / fallback
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    heading = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Text Document")
    return [ExtractedPage(page_number=1, section=heading[:80], text=text)]


def detect_document_language(text: str) -> str:
    """Detect en, hi, or, or mixed from Unicode script counts."""
    hi_cnt = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    or_cnt = sum(1 for ch in text if "\u0b00" <= ch <= "\u0b7f")
    en_cnt = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    active = sum(1 for c in (hi_cnt, or_cnt, en_cnt) if c > 15)
    if active > 1:
        return "mixed"
    if or_cnt > hi_cnt and or_cnt > en_cnt:
        return "or"
    if hi_cnt > en_cnt:
        return "hi"
    return "en"


_SERVICE_PATTERNS = [
    ("subhadra_scheme", "Subhadra Scheme", ("subhadra", "सुभद्रा", "ସୁଭଦ୍ରା")),
    ("caste_certificate", "Caste Certificate", ("caste certificate", "जाति प्रमाण", "ଜାତି ପ୍ରମାଣପତ୍ର")),
    ("income_certificate", "Income Certificate", ("income certificate", "आय प्रमाण", "ଆୟ ପ୍ରମାଣପତ୍ର")),
    ("residence_certificate", "Residence Certificate", ("residence certificate", "domicile", "निवास प्रमाण", "ବାସସ୍ଥାନ")),
    ("bonafide_certificate", "Bonafide Certificate", ("bonafide", "bona fide", "बोनाफाइड", "ବୋନାଫାଇଡ୍")),
    ("aadhaar_services", "Aadhaar Card", ("aadhaar", "aadhar", "uidai", "आधार", "ଆଧାର")),
    ("pan_card", "PAN Card", ("pan card", "form 49a", "nsdl", "पैन कार्ड", "ପ୍ୟାନ୍")),
    ("voter_id", "Voter ID Card", ("voter id", "epic", "form 6", "वोटर", "ଭୋଟର")),
    ("legal_documents", "Legal Documents", ("affidavit", "legal document", "notary", "stamp paper")),
]


def classify_document(pages: list[ExtractedPage], explicit_service_code: Optional[str] = None) -> ClassificationResult:
    """Identify service, department, language, and whether human confirmation is required."""
    full_text = "\n".join(p.text for p in pages)
    lower = full_text.lower()
    lang = detect_document_language(full_text)

    dept_match = re.search(r"(Government of [A-Za-z]+|Department of [A-Za-z &]+|Revenue Department)", full_text, re.I)
    department = dept_match.group(1) if dept_match else None

    date_match = re.search(r"\b(20\d{2}[-/]\d{2}[-/]\d{2}|20\d{2})\b", full_text)
    version_date = date_match.group(1) if date_match else None

    if explicit_service_code:
        return ClassificationResult(
            service_name=explicit_service_code.replace("_", " ").title(),
            service_code=explicit_service_code,
            department=department,
            document_type="government_guide",
            language=lang,
            version_or_date=version_date,
            confidence=0.95,
            requires_confirmation=False,
        )

    for code, name, kws in _SERVICE_PATTERNS:
        hits = sum(1 for kw in kws if kw in lower)
        if hits >= 1:
            conf = min(0.95, 0.65 + 0.15 * hits)
            return ClassificationResult(
                service_name=name,
                service_code=code,
                department=department,
                document_type="government_guide",
                language=lang,
                version_or_date=version_date,
                confidence=conf,
                requires_confirmation=conf < 0.5,
            )

    return ClassificationResult(
        service_name=None,
        service_code=None,
        department=department,
        document_type="unknown",
        language=lang,
        version_or_date=version_date,
        confidence=0.2,
        requires_confirmation=True,
    )


_FACT_RULES = [
    ("eligibility", r"(eligib|who can apply|age\s+\d+|resident of|पात्र|ଯୋଗ୍ୟ)"),
    ("required_documents", r"(required document|documents required|submit|aadhaar|ror|patta|दस्तावेज|ଡକ୍ୟୁମେଣ୍ଟ)"),
    ("fees", r"(fee|fees|charge|charges|rs\.?|₹|inr|free of cost|शुल्क|ଟଙ୍କା)"),
    ("processing_time", r"(processing time|within \d+ days|working days|delivery|समय|ଦିନ)"),
    ("online_links", r"(https?://\S+|edistrict\.odisha\.gov\.in)"),
    ("application_process", r"(step\s*\d+|how to apply|apply online|procedure|आवेदन|ଆବେଦନ)"),
]


def extract_structured_facts(filename: str, pages: list[ExtractedPage]) -> list[StructuredFact]:
    """Deterministically extract traceable structured fact candidates with page & section."""
    facts: list[StructuredFact] = []
    for page in pages:
        sentences = re.split(r"(?<=[.!?।])\s+|\n+", page.text)
        for sent in sentences:
            s = sent.strip()
            if len(s) < 10:
                continue
            for field_type, pattern in _FACT_RULES:
                if re.search(pattern, s, re.I):
                    facts.append(
                        StructuredFact(
                            field_type=field_type,
                            value=s,
                            source_document=filename,
                            page_number=page.page_number,
                            section=page.section,
                            confidence=0.85,
                            evidence=s,
                            verification_status="pending",
                        )
                    )
                    break
    return facts


def run_document_intelligence(
    filename: str,
    raw_bytes: bytes,
    explicit_service_code: Optional[str] = None,
) -> dict[str, Any]:
    """Run full Phase 2 extraction, classification, and structured fact extraction."""
    pages = extract_document_pages(filename, raw_bytes)
    classification = classify_document(pages, explicit_service_code=explicit_service_code)
    facts = extract_structured_facts(filename, pages)
    return {
        "filename": filename,
        "page_count": len(pages),
        "ocr_required": any(p.ocr_required for p in pages),
        "ocr_applied": any(p.ocr_applied for p in pages),
        "classification": asdict(classification),
        "pages": [asdict(p) for p in pages],
        "structured_facts": [asdict(f) for f in facts],
    }
