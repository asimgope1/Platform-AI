"""Phase 2-3: Generic, deterministic section-aware parser and spoken summary generator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from services.knowledge.document_intelligence import ExtractedPage

_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\.\s+([A-Za-z][A-Za-z0-9\s\(\)/&-]{2,80})\s*$")
_TOC_LINE_RE = re.compile(r"\.{3,}\s*\d+\s*$")
_BOILERPLATE_RE = re.compile(
    r"(research date:|service directory\s*\||end of guide|table of contents|page\s+\d+\s*$)",
    re.IGNORECASE,
)

_SUBSECTION_MAP = {
    "eligibility": re.compile(r"^(eligibility|who may apply|who can apply|criteria)\b", re.IGNORECASE),
    "documents": re.compile(r"^(document checklist|required documents|documents required|documents)\b", re.IGNORECASE),
    "steps": re.compile(r"^(typical application steps|application steps|how to apply|steps|where to apply)\b", re.IGNORECASE),
}


@dataclass
class ParsedSection:
    section_title: str
    parent_section: Optional[str] = None
    page_start: int = 1
    page_end: int = 1
    overview: list[str] = field(default_factory=list)
    eligibility: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)


def _is_named_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 60 or s.endswith(".") or s.endswith("?") or s.endswith(":"):
        return False
    if _BOILERPLATE_RE.search(s) or _TOC_LINE_RE.search(s):
        return False
    words = s.split()
    return 1 <= len(words) <= 6 and all(w[0].isupper() for w in words if w and w[0].isalpha())


def parse_sections(pages: list[ExtractedPage]) -> list[ParsedSection]:
    """Deterministically parse numbered/named sections and subsections from extracted pages."""
    sections: list[ParsedSection] = []
    current: Optional[ParsedSection] = None
    active_sub: str = "overview"

    for page in pages:
        for raw_line in (page.text or "").splitlines():
            line = raw_line.strip()
            if not line or _TOC_LINE_RE.search(line) or _BOILERPLATE_RE.search(line):
                continue

            m_num = _NUMBERED_HEADING_RE.match(line)
            if m_num:
                title = m_num.group(2).strip()
                current = ParsedSection(
                    section_title=title,
                    page_start=page.page_number,
                    page_end=page.page_number,
                )
                sections.append(current)
                active_sub = "overview"
                continue

            matched_sub = None
            for sub_key, sub_re in _SUBSECTION_MAP.items():
                if sub_re.match(line):
                    matched_sub = sub_key
                    break
            if matched_sub:
                active_sub = matched_sub
                continue

            if _is_named_heading(line) and (current is None or active_sub != "overview"):
                current = ParsedSection(
                    section_title=line,
                    page_start=page.page_number,
                    page_end=page.page_number,
                )
                sections.append(current)
                active_sub = "overview"
                continue

            if current is None:
                continue

            current.page_end = max(current.page_end, page.page_number)
            clean_item = re.sub(r"^[\-\*\•\x7f]+\s*", "", line).strip()
            if not clean_item:
                continue
            getattr(current, active_sub).append(clean_item)

    return sections


def split_text_sections(text: str, default_title: str = "Overview") -> list[tuple[str, str]]:
    """Split raw guide text into (title, body) blocks on headings, keeping every line verbatim.

    Numbered headings ("4. Caste Certificate") are preferred; title-case named headings are used
    only when the text has no numbered headings. Text before the first heading becomes
    ``default_title``.
    """
    lines = (text or "").splitlines()
    numbered = [i for i, ln in enumerate(lines) if _NUMBERED_HEADING_RE.match(ln.strip()) and not _TOC_LINE_RE.search(ln)]
    if numbered:
        starts = numbered
    else:
        starts = [i for i, ln in enumerate(lines) if _is_named_heading(ln)]

    def _title(i: int) -> str:
        m = _NUMBERED_HEADING_RE.match(lines[i].strip())
        return (m.group(2) if m else lines[i]).strip()

    blocks: list[tuple[str, str]] = []
    first = starts[0] if starts else len(lines)
    head = "\n".join(lines[:first]).strip()
    if head:
        blocks.append((default_title, head))
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        body = "\n".join(lines[i:end]).strip()
        title = _title(i)
        # Truncated duplicate headings (e.g. "12. Common citizen p") merge into the next block.
        if blocks and n + 1 < len(starts) and _title(starts[n + 1]).lower().startswith(title.lower()) and len(body) < 80:
            continue
        if body:
            blocks.append((title, body))
    return blocks


def build_spoken_summary(sec: ParsedSection) -> Optional[str]:
    """Build a concise, source-grounded spoken summary without inventing facts."""
    parts: list[str] = []
    if sec.overview:
        overview_text = " ".join(sec.overview[:2]).strip()
        if len(overview_text) >= 20:
            parts.append(overview_text if overview_text.endswith(".") else f"{overview_text}.")

    if not parts:
        return None

    if sec.eligibility:
        elig = "; ".join(sec.eligibility[:3]).rstrip(".")
        parts.append(f"Eligibility: {elig}.")
    if sec.documents:
        docs = ", ".join(sec.documents[:5]).rstrip(".")
        parts.append(f"Required documents: {docs}.")
    if sec.steps:
        steps = "; ".join(sec.steps[:3]).rstrip(".")
        parts.append(f"Application steps: {steps}.")

    return " ".join(parts)


async def refine_spoken_summary_with_gemma(section_title: str, raw_summary: str) -> str:
    """Optionally polish a deterministic spoken_summary using Ollama/Gemma; falls back to raw_summary."""
    import os
    import httpx

    base_url = os.getenv("OLLAMA_BASE_URL", "").rstrip("/")
    model_name = os.getenv("OLLAMA_GEMMA_MODEL", "")
    if not base_url or not model_name or not raw_summary:
        return raw_summary

    prompt = (
        f"Rewrite the following verified facts about '{section_title}' into 1-2 brief, natural "
        f"spoken sentences for a phone helpline. Do NOT add or invent any facts.\n\n{raw_summary}"
    )
    try:
        from providers.chat.ollama_native import is_ollama_url, ollama_chat

        if is_ollama_url(base_url):
            polished = await ollama_chat(
                base_url, model_name, [{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=120, timeout=5.0,
            )
            if len(polished) >= 20:
                return polished
            return raw_summary
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 120,
                    "temperature": 0.1,
                },
            )
            if resp.status_code == 200:
                polished = resp.json()["choices"][0]["message"]["content"].strip()
                if len(polished) >= 20:
                    return polished
    except Exception:
        pass
    return raw_summary
