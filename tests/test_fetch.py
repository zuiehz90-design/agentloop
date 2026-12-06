"""The fetch tool must refuse internal addresses and mark content untrusted."""

from __future__ import annotations

import asyncio

import httpx

from agentloop.tools.fetch import FetchUrlTool


def run(coro):
    return asyncio.run(coro)


def resolver_for(*addresses):
    async def resolve(host, port):
        return list(addresses)

    return resolve


def make_tool(handler, *, resolver=None, max_bytes=200_000):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return FetchUrlTool(
        client,
        resolver=resolver or resolver_for("93.184.216.34"),
        max_bytes=max_bytes,
    )


def test_loopback_is_refused_before_any_request():
    called = False

    def handler(request):  # pragma: no cover - must not run
        nonlocal called
        called = True
        raise AssertionError

    result = run(
        make_tool(handler, resolver=resolver_for("127.0.0.1")).execute(
            {"url": "http://localhost/admin"}
        )
    )
    assert not result.ok
    assert "non-public" in (result.error or "")
    assert called is False


def test_private_address_is_refused():
    result = run(
        make_tool(lambda request: None, resolver=resolver_for("10.0.0.5")).execute(
            {"url": "http://example.com/"}
        )
    )
    assert not result.ok
    assert "non-public" in (result.error or "")


def test_non_http_scheme_is_refused():
    result = run(make_tool(lambda request: None).execute({"url": "file:///etc/passwd"}))
    assert not result.ok
    assert "http" in (result.error or "")


def test_embedded_credentials_are_refused():
    result = run(make_tool(lambda request: None).execute({"url": "https://user:pass@example.com/"}))
    assert not result.ok
    assert "credentials" in (result.error or "")


def test_missing_url_is_refused():
    assert run(make_tool(lambda request: None).execute({})).ok is False


def test_invalid_port_is_refused_not_raised():
    result = run(make_tool(lambda request: None).execute({"url": "http://example.com:99999/"}))
    assert not result.ok
    assert "invalid port" in (result.error or "")


def test_resolution_failure_is_reported():
    async def failing(host, port):
        raise OSError("dns down")

    result = run(
        make_tool(lambda request: None, resolver=failing).execute({"url": "https://example.com/"})
    )
    assert not result.ok
    assert "cannot resolve" in (result.error or "")


def test_html_is_reduced_to_readable_text_and_marked_untrusted():
    def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><style>x{}</style></head><body><h1>Hello</h1>"
            "<script>alert(1)</script><p>World &amp; friends</p></body></html>",
        )

    result = run(make_tool(handler).execute({"url": "https://example.com/page"}))
    assert result.ok
    assert result.content.startswith('<untrusted-web-content url="https://example.com/page">')
    assert "Hello" in result.content
    assert "World & friends" in result.content
    assert "alert" not in result.content
    assert result.data["content_type"] == "text/html"


def test_plain_text_is_returned_verbatim():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="line 1\nline 2")

    result = run(make_tool(handler).execute({"url": "https://example.com/raw"}))
    assert result.ok
    assert "line 1\nline 2" in result.content


def test_redirects_are_not_followed():
    def handler(request):
        return httpx.Response(302, headers={"location": "http://169.254.169.254/"})

    result = run(make_tool(handler).execute({"url": "https://example.com/"}))
    assert not result.ok
    assert "redirect" in (result.error or "")


def test_http_errors_are_failures():
    def handler(request):
        return httpx.Response(404, headers={"content-type": "text/plain"}, text="gone")

    result = run(make_tool(handler).execute({"url": "https://example.com/"}))
    assert not result.ok
    assert "404" in (result.error or "")


def test_binary_content_types_are_refused():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")

    result = run(make_tool(handler).execute({"url": "https://example.com/doc.pdf"}))
    assert not result.ok
    assert "content type" in (result.error or "")


def test_output_is_truncated_at_the_byte_limit():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="abcdefghijklmnop")

    result = run(make_tool(handler, max_bytes=10).execute({"url": "https://example.com/"}))
    assert result.ok
    assert result.data["truncated"] is True
    assert "[content truncated" in result.content
    assert "abcdefghij" in result.content


def test_empty_page_reports_no_readable_text():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/html"}, text="<html></html>")

    result = run(make_tool(handler).execute({"url": "https://example.com/"}))
    assert result.ok
    assert "(no readable text)" in result.content


def test_timeout_is_a_failure(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    result = run(make_tool(handler).execute({"url": "https://example.com/"}))
    assert not result.ok
    assert "timed out" in (result.error or "")
