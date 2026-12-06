"""Search results are parsed as data and never followed automatically."""

from __future__ import annotations

import asyncio

import httpx

from agentloop.tools.search import WebSearchTool, parse_results

PAGE = """
<div class="result">
  <a rel="nofollow" class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">Example &amp; Page</a>
  <a class="result__snippet">A <b>useful</b> snippet.</a>
</div>
<div class="result">
  <a rel="nofollow" class="result__a"
     href="https://other.example/docs">Other docs</a>
  <a class="result__snippet">Second result.</a>
</div>
<div class="result">
  <a class="result__a" href="https://third.example/">Third</a>
</div>
"""


def run(coro):
    return asyncio.run(coro)


def make_tool(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return WebSearchTool(client, **kwargs)


def test_parse_results_decodes_redirect_and_strips_tags():
    results = parse_results(PAGE, max_results=5)
    assert [result["title"] for result in results] == [
        "Example & Page",
        "Other docs",
        "Third",
    ]
    assert results[0]["url"] == "https://example.com/page"
    assert results[0]["snippet"] == "A useful snippet."
    assert results[2]["snippet"] == ""


def test_relative_duckduckgo_redirect_is_decoded():
    page = '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.org%2F">Relative</a>'
    assert parse_results(page)[0]["url"] == "https://example.org/"


def test_lite_markup_is_parsed():
    page = """
    <tr><td>1.</td><td>
      <a rel="nofollow" href="https://example.net/lite" class='result-link'>Lite</a>
    </td></tr>
    <tr><td class='result-snippet'>A lite snippet.</td></tr>
    """
    result = parse_results(page)[0]
    assert result == {
        "title": "Lite",
        "url": "https://example.net/lite",
        "snippet": "A lite snippet.",
    }


def test_max_results_is_respected():
    assert len(parse_results(PAGE, max_results=2)) == 2


def test_search_returns_marked_untrusted_results():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["body"] = request.content.decode()
        return httpx.Response(200, text=PAGE, headers={"content-type": "text/html"})

    result = run(make_tool(handler).execute({"query": "agent loops"}))
    assert result.ok
    assert captured["method"] == "POST"
    assert "q=agent+loops" in captured["body"]
    assert result.content.startswith("<untrusted-web-search")
    assert "https://example.com/page" in result.content
    assert result.data["results"][0]["title"] == "Example & Page"


def test_search_with_no_results_is_not_an_error():
    def handler(request):
        return httpx.Response(200, text="<html>nothing</html>")

    result = run(make_tool(handler).execute({"query": "no such thing"}))
    assert result.ok
    assert "(no results)" in result.content
    assert result.data["results"] == []


def test_search_http_error_is_a_failure():
    def handler(request):
        return httpx.Response(503, text="down")

    result = run(make_tool(handler).execute({"query": "query"}))
    assert not result.ok
    assert "503" in (result.error or "")


def test_search_requires_a_real_query():
    assert run(make_tool(lambda request: None).execute({"query": "x"})).ok is False
    assert run(make_tool(lambda request: None).execute({})).ok is False


def test_search_validates_result_count():
    result = run(make_tool(lambda request: None).execute({"query": "query", "max_results": 50}))
    assert not result.ok


def test_search_timeout_is_a_failure():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    result = run(make_tool(handler).execute({"query": "query"}))
    assert not result.ok
    assert "timed out" in (result.error or "")
