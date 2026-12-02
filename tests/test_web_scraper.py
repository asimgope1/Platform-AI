import socket
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from services.knowledge.web_scraper import (
    crawl_and_chunk,
    extract_text_from_html,
    parse_sitemap_xml,
    scrape_and_chunk_url,
    validate_public_url,
)


def test_extract_text_preserves_structure_and_strips_boilerplate():
    html = """
    <html>
      <head>
        <title>Subhadra Portal</title>
        <link rel="canonical" href="https://odisha.gov.in/subhadra" />
        <script>alert(1)</script>
      </head>
      <body>
        <div class="cookie-banner">Accept cookies</div>
        <nav>Home | About</nav>
        <h1>Subhadra Scheme</h1>
        <ul><li>Age 21 to 60</li><li>Income up to 2.5 Lakh</li></ul>
        <table><tr><th>Document</th><th>Required</th></tr><tr><td>Aadhaar</td><td>Yes</td></tr></table>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    res = extract_text_from_html(html)
    assert res["title"] == "Subhadra Portal"
    assert res["canonical_url"] == "https://odisha.gov.in/subhadra"
    assert "# Subhadra Scheme" in res["text"]
    assert "- Age 21 to 60" in res["text"]
    assert "| Document | Required |" in res["text"]
    assert "Accept cookies" not in res["text"]
    assert "alert(1)" not in res["text"]


def test_ssrf_blocks_private_loopback_and_dns_rebinding():
    with pytest.raises(ValueError):
        validate_public_url("http://127.0.0.1:8000/health")
    with pytest.raises(ValueError):
        validate_public_url("http://10.0.0.1/admin")
    with pytest.raises(ValueError):
        validate_public_url("http://169.254.169.254/latest/meta-data/")

    # DNS rebinding: public domain resolves to private IP
    with patch("services.knowledge.web_scraper.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.133", 80))]):
        with pytest.raises(ValueError, match="Blocked non-public resolved IP"):
            validate_public_url("https://rebind.example.com/page")


def _mock_async_client(responses):
    client = AsyncMock()
    client.get = AsyncMock(side_effect=responses)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


@pytest.mark.asyncio
async def test_redirect_to_private_ip_blocked():
    r1 = MagicMock(status_code=302, headers={"location": "http://127.0.0.1:8000/secret"})
    client = _mock_async_client([r1])
    with patch("services.knowledge.web_scraper.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=client):
            with pytest.raises(ValueError, match="Blocked non-public IP"):
                await scrape_and_chunk_url("https://example.com/start")


@pytest.mark.asyncio
async def test_oversized_and_invalid_content_type_blocked():
    r_big = MagicMock(status_code=200, headers={"content-type": "text/html", "content-length": "5000000"}, content=b"x" * 100, text="x" * 100)
    r_big.raise_for_status = MagicMock()
    r_pdf = MagicMock(status_code=200, headers={"content-type": "application/pdf"}, content=b"%PDF", text="%PDF")
    r_pdf.raise_for_status = MagicMock()

    with patch("services.knowledge.web_scraper.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_big])):
            with pytest.raises(ValueError, match="exceeds max_bytes"):
                await scrape_and_chunk_url("https://example.com/big", max_bytes=1000)

        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_pdf])):
            with pytest.raises(ValueError, match="Unsupported content-type"):
                await scrape_and_chunk_url("https://example.com/doc.pdf")


@pytest.mark.asyncio
async def test_empty_malformed_duplicate_and_changed_content():
    r_empty = MagicMock(status_code=200, headers={"content-type": "text/html"}, content=b"<html></html>", text="<html></html>")
    r_empty.raise_for_status = MagicMock()

    html_v1 = "<html><head><title>Guide</title></head><body><p>Apply at Jana Seva Kendra for Subhadra Scheme.</p></body></html>"
    r_v1 = MagicMock(status_code=200, headers={"content-type": "text/html"}, content=html_v1.encode(), text=html_v1)
    r_v1.raise_for_status = MagicMock()

    html_v2 = "<html><head><title>Guide</title></head><body><p>Apply at Jana Seva Kendra or Mo Seba Kendra.</p></body></html>"
    r_v2 = MagicMock(status_code=200, headers={"content-type": "text/html"}, content=html_v2.encode(), text=html_v2)
    r_v2.raise_for_status = MagicMock()

    with patch("services.knowledge.web_scraper.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_empty])):
            res_empty = await scrape_and_chunk_url("https://example.com/empty")
            assert res_empty["status"] == "low_quality_skipped"

        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_v1])):
            res1 = await scrape_and_chunk_url("https://example.com/guide")
            assert res1["status"] == "ingested"
            assert res1["chunk_count"] >= 1
            h1 = res1["content_hash"]

        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_v1])):
            res_dup = await scrape_and_chunk_url("https://example.com/guide", known_hashes={"https://example.com/guide": h1})
            assert res_dup["status"] == "unchanged_skipped"
            assert res_dup["chunk_count"] == 0

        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_v2])):
            res_upd = await scrape_and_chunk_url("https://example.com/guide", known_hashes={"https://example.com/guide": h1})
            assert res_upd["status"] == "updated"
            assert res_upd["chunk_count"] >= 1


@pytest.mark.asyncio
async def test_timeout_and_http_errors():
    client_timeout = AsyncMock()
    client_timeout.get = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))
    client_timeout.__aenter__ = AsyncMock(return_value=client_timeout)
    client_timeout.__aexit__ = AsyncMock(return_value=False)

    with patch("services.knowledge.web_scraper.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=client_timeout):
            with pytest.raises(httpx.ReadTimeout):
                await scrape_and_chunk_url("https://example.com/slow")


@pytest.mark.asyncio
async def test_sitemap_and_bounded_crawl():
    xml = "<urlset><url><loc>https://example.com/a</loc></url><url><loc>https://example.com/b</loc></url></urlset>"
    urls = parse_sitemap_xml(xml)
    assert urls == ["https://example.com/a", "https://example.com/b"]

    html = "<html><head><title>Page</title></head><body><p>Jana Seva Kendra citizen services guide.</p><a href='/b'>B</a></body></html>"
    r_ok = MagicMock(status_code=200, headers={"content-type": "text/html"}, content=html.encode(), text=html)
    r_ok.raise_for_status = MagicMock()

    with patch("services.knowledge.web_scraper.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
        with patch("services.knowledge.web_scraper.httpx.AsyncClient", return_value=_mock_async_client([r_ok, r_ok])):
            crawl_res = await crawl_and_chunk(urls, allowed_domains=["example.com"], max_pages=2, max_depth=0)
            assert crawl_res["pages_processed"] == 2
            assert crawl_res["errors"] == []
