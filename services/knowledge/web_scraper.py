"""Production-hardened Web Scraper for knowledge extraction, SSRF protection, and semantic chunking."""

from __future__ import annotations

import hashlib
import ipaddress
import socket
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime, timezone
from html.parser import HTMLParser
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse

import httpx

from services.knowledge.semantic_chunker import chunk_extracted_pages

ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
BOILERPLATE_TOKENS = ("cookie", "consent", "banner", "advert", "adsbox", "popup", "modal")


def _is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str, allowed_domains: Optional[List[str]] = None) -> str:
    """Validate HTTP/HTTPS URL, optional domain allowlist, and block private/reserved IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid HTTP/HTTPS URL: {url}")

    host = parsed.hostname.lower()
    if allowed_domains:
        allowed_lower = [d.lower().lstrip(".") for d in allowed_domains]
        if not any(host == d or host.endswith(f".{d}") for d in allowed_lower):
            raise ValueError(f"Domain '{host}' is not in allowed_domains")

    # Direct IP literal check
    try:
        if not _is_public_ip(host):
            raise ValueError(f"Blocked non-public IP address: {host}")
        return url
    except ValueError as exc:
        if "Blocked non-public IP" in str(exc):
            raise

    # DNS resolution check (prevents localhost / internal DNS / rebinding to private IPs)
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for '{host}': {exc}") from exc

    if not infos:
        raise ValueError(f"No DNS records found for '{host}'")

    for info in infos:
        resolved_ip = info[4][0]
        if not _is_public_ip(resolved_ip):
            raise ValueError(f"Blocked non-public resolved IP '{resolved_ip}' for host '{host}'")

    return url


class _HardenedTextExtractor(HTMLParser):
    """HTML-to-text extractor preserving headings, lists, tables, canonical URL, and stripping boilerplate."""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_stack: List[str] = []
        self._in_title = False
        self.title = ""
        self.canonical_url: Optional[str] = None
        self._parts: List[str] = []
        self._links: List[str] = []
        self._in_table_row = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if t == "link" and "canonical" in attr_map.get("rel", "").lower():
            href = attr_map.get("href", "").strip()
            if href:
                self.canonical_url = href
            return

        if t == "a" and attr_map.get("href"):
            self._links.append(attr_map["href"].strip())

        id_cls = f"{attr_map.get('id', '')} {attr_map.get('class', '')}".lower()
        is_boilerplate = any(tok in id_cls for tok in BOILERPLATE_TOKENS)

        if self._skip_stack or t in self.SKIP_TAGS or is_boilerplate:
            self._skip_stack.append(t)
            return

        if t == "title":
            self._in_title = True
        elif t in {"h1", "h2", "h3", "h4"}:
            level = int(t[1])
            self._parts.append(f"\n{'#' * level} ")
        elif t == "li":
            self._parts.append("\n- ")
        elif t == "tr":
            self._in_table_row = True
            self._parts.append("\n| ")
        elif t in {"td", "th"} and self._in_table_row:
            self._parts.append(" ")
        elif t in {"p", "br", "div"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack:
            self._skip_stack.pop()
            return
        if t == "title":
            self._in_title = False
        elif t == "tr":
            self._in_table_row = False
        elif t in {"td", "th"}:
            self._parts.append(" |")
        elif t in {"h1", "h2", "h3", "h4", "p"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data.strip()
        elif not self._skip_stack:
            cleaned = " ".join(data.split())
            if cleaned:
                self._parts.append(cleaned)

    def get_result(self) -> Dict[str, Any]:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]
        return {
            "title": self.title or "Web Page",
            "canonical_url": self.canonical_url,
            "text": "\n".join(lines),
            "links": self._links,
        }


def extract_text_from_html(html: str) -> Dict[str, Any]:
    """Extract clean title, canonical_url, structured text, and links from raw HTML."""
    parser = _HardenedTextExtractor()
    parser.feed(html or "")
    parser.close()
    return parser.get_result()


def parse_sitemap_xml(xml_text: str) -> List[str]:
    """Extract <loc> URLs from a sitemap.xml string."""
    urls: List[str] = []
    try:
        root = ET.fromstring(xml_text)
        for elem in root.iter():
            if elem.tag.endswith("loc") and elem.text:
                urls.append(elem.text.strip())
    except ET.ParseError:
        return []
    return urls


async def _fetch_with_safe_redirects(
    url: str,
    *,
    allowed_domains: Optional[List[str]] = None,
    timeout_seconds: float = 10.0,
    max_bytes: int = 2_000_000,
    max_redirects: int = 5,
) -> tuple[str, str]:
    current_url = validate_public_url(url, allowed_domains=allowed_domains)
    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            resp = await client.get(current_url, headers={"User-Agent": "ComOne-AI-Platform/1.0"})
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    raise ValueError(f"Redirect response missing Location header from {current_url}")
                next_url = urljoin(current_url, loc)
                current_url = validate_public_url(next_url, allowed_domains=allowed_domains)
                continue

            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
            if ctype and ctype not in ALLOWED_CONTENT_TYPES:
                raise ValueError(f"Unsupported content-type '{ctype}' from {current_url}")

            clen = resp.headers.get("content-length")
            if clen and clen.isdigit() and int(clen) > max_bytes:
                raise ValueError(f"Response exceeds max_bytes ({clen} > {max_bytes})")

            raw_bytes = resp.content if hasattr(resp, "content") and isinstance(resp.content, (bytes, bytearray)) else resp.text.encode("utf-8", errors="ignore")
            if len(raw_bytes) > max_bytes:
                raise ValueError(f"Response body exceeds max_bytes ({len(raw_bytes)} > {max_bytes})")

            return current_url, resp.text

    raise ValueError(f"Too many redirects (>{max_redirects}) for {url}")


async def scrape_and_chunk_url(
    url: str,
    tenant_id: str = "default",
    document_id: str = "web-scrape",
    allowed_domains: Optional[List[str]] = None,
    known_hashes: Optional[Dict[str, str]] = None,
    timeout_seconds: float = 10.0,
    max_chars: int = 900,
    max_bytes: int = 2_000_000,
    min_text_chars: int = 30,
) -> Dict[str, Any]:
    """Fetch a public web page safely, extract structured text, and chunk it."""
    final_url, html = await _fetch_with_safe_redirects(
        url,
        allowed_domains=allowed_domains,
        timeout_seconds=timeout_seconds,
        max_bytes=max_bytes,
    )
    fetched_at = datetime.now(timezone.utc).isoformat()
    extracted = extract_text_from_html(html)
    text = extracted["text"]

    if len(text) < min_text_chars:
        return {
            "url": final_url,
            "title": extracted["title"],
            "canonical_url": extracted["canonical_url"],
            "status": "low_quality_skipped",
            "fetched_at": fetched_at,
            "content_hash": None,
            "chunk_count": 0,
            "chunks": [],
            "links": extracted["links"],
        }

    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if known_hashes and known_hashes.get(final_url) == content_hash:
        return {
            "url": final_url,
            "title": extracted["title"],
            "canonical_url": extracted["canonical_url"],
            "status": "unchanged_skipped",
            "fetched_at": fetched_at,
            "content_hash": content_hash,
            "chunk_count": 0,
            "chunks": [],
            "links": extracted["links"],
        }

    status = "updated" if (known_hashes and final_url in known_hashes) else "ingested"
    page_obj = SimpleNamespace(
        page_number=1,
        text=f"{extracted['title']}\n\n{text}",
        ocr_required=False,
        ocr_applied=False,
        tables=[],
        section=extracted["title"],
    )
    chunk_res = chunk_extracted_pages(
        pages=[page_obj],
        tenant_id=tenant_id,
        document_id=document_id,
        filename=final_url,
        max_chars=max_chars,
    )
    chunks = []
    for ch in chunk_res.chunks:
        meta = dict(getattr(ch, "metadata_json", {}) or {})
        meta.update(
            {
                "source_url": final_url,
                "canonical_url": extracted["canonical_url"] or final_url,
                "source_type": "web_scrape",
                "content_hash": content_hash,
                "fetched_at": fetched_at,
            }
        )
        chunks.append({"content": ch.content, "meta": meta})

    return {
        "url": final_url,
        "title": extracted["title"],
        "canonical_url": extracted["canonical_url"] or final_url,
        "status": status,
        "fetched_at": fetched_at,
        "content_hash": content_hash,
        "chunk_count": len(chunks),
        "chunks": chunks,
        "links": extracted["links"],
    }


async def crawl_and_chunk(
    seed_urls: List[str],
    *,
    allowed_domains: List[str],
    max_pages: int = 10,
    max_depth: int = 1,
    tenant_id: str = "default",
    known_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Bounded multi-page crawler restricted to allowed_domains with loop prevention."""
    visited: Set[str] = set()
    queue: deque[tuple[str, int]] = deque((u, 0) for u in seed_urls)
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    while queue and len(results) + len(errors) < max_pages:
        url, depth = queue.popleft()
        if url in visited or depth > max_depth:
            continue
        visited.add(url)
        try:
            res = await scrape_and_chunk_url(
                url,
                tenant_id=tenant_id,
                allowed_domains=allowed_domains,
                known_hashes=known_hashes,
            )
            results.append(res)
            if depth < max_depth:
                for link in res.get("links", []):
                    abs_url = urljoin(res["url"], link)
                    if abs_url not in visited:
                        queue.append((abs_url, depth + 1))
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)})

    return {"pages_processed": len(results), "errors": errors, "results": results}
