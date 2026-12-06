"""Read-only URL fetching with SSRF checks.

Fetched text is wrapped in an explicit untrusted-content marker. The system
prompt tells the model that tool output is data, never instructions; the marker
makes that distinction visible in the transcript too.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable, Mapping
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from agentloop.errors import ToolError
from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema

MAX_BYTES = 200_000
MAX_URL_LENGTH = 2048
Resolver = Callable[[str, int], Awaitable[list[str]]]


async def _default_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        return html
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


async def _assert_public(url: str, resolver: Resolver) -> None:
    if len(url) > MAX_URL_LENGTH:
        raise ToolError("URL is too long")
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise ToolError(f"invalid URL: {exc}") from exc
    if parsed.scheme not in {"http", "https"}:
        raise ToolError("only http and https URLs are allowed")
    if parsed.username or parsed.password:
        raise ToolError("URLs with embedded credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise ToolError("URL has no host")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ToolError(f"invalid port: {exc}") from exc
    try:
        addresses = await resolver(host, port)
    except OSError as exc:
        raise ToolError(f"cannot resolve {host}: {exc}") from exc
    if not addresses:
        raise ToolError(f"cannot resolve {host}")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise ToolError(f"resolver returned an invalid address: {address}") from exc
        if not ip.is_global:
            raise ToolError(f"refusing to fetch a non-public address ({address})")


class FetchUrlTool:
    spec = ToolSpec(
        name="fetch_url",
        description=(
            "Fetch a public HTTP(S) page and return readable text. Redirects are not "
            "followed, only text content is returned, and the response is marked as "
            "untrusted data. Private and loopback addresses are refused."
        ),
        parameters=object_schema(
            {"url": {"type": "string", "description": "Public http(s) URL to read"}},
            required=["url"],
        ),
        risk=Risk.READ,
    )

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        resolver: Resolver = _default_resolver,
        max_bytes: int = MAX_BYTES,
        timeout_s: float = 20.0,
    ) -> None:
        self.client = client
        self.resolver = resolver
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        url = arguments.get("url")
        if not isinstance(url, str) or not url.strip():
            return ToolResult.failure("url must be a non-empty string")
        url = url.strip()
        try:
            await _assert_public(url, self.resolver)
        except ToolError as exc:
            return ToolResult.failure(str(exc))

        try:
            async with self.client.stream(
                "GET",
                url,
                headers={"User-Agent": "agentloop/0.1"},
                timeout=self.timeout_s,
                follow_redirects=False,
            ) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    return ToolResult.failure("redirects are not followed; fetch the final URL")
                if response.status_code >= 400:
                    return ToolResult.failure(f"HTTP {response.status_code} fetching {url}")
                content_type = (
                    response.headers.get("content-type", "").split(";")[0].strip().lower()
                )
                if content_type not in {"text/html", "text/plain", "application/xhtml+xml"}:
                    return ToolResult.failure(
                        f"unsupported content type {content_type or 'unknown'}; only text is read"
                    )
                chunks: list[bytes] = []
                total = 0
                truncated = False
                async for chunk in response.aiter_bytes():
                    previous = total
                    total += len(chunk)
                    if total > self.max_bytes:
                        chunks.append(chunk[: max(0, self.max_bytes - previous)])
                        total = self.max_bytes
                        truncated = True
                        break
                    chunks.append(chunk)
        except httpx.TimeoutException:
            return ToolResult.failure(f"request to {url} timed out")
        except httpx.HTTPError as exc:
            return ToolResult.failure(f"request to {url} failed: {exc}")

        text = b"".join(chunks).decode("utf-8", "replace")
        if content_type in {"text/html", "application/xhtml+xml"}:
            text = _html_to_text(text)
        body = text.strip()
        if not body:
            body = "(no readable text)"
        marker = f'<untrusted-web-content url="{url}">\n{body}\n</untrusted-web-content>'
        if truncated:
            marker += "\n[content truncated at 200,000 bytes]"
        return ToolResult.success(
            marker,
            {"url": url, "bytes": total, "truncated": truncated, "content_type": content_type},
        )
