"""HTTP plumbing shared by the API adapters."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from agentloop.errors import LLMError

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        seconds = (moment - datetime.now(UTC)).total_seconds()
    return max(0.0, seconds)


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip()[:300] or response.reason_phrase
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"][:300]
        if isinstance(error, str):
            return error[:300]
        if isinstance(payload.get("message"), str):
            return payload["message"][:300]
    return str(payload)[:300]


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
    max_attempts: int = 3,
    backoff_s: float = 0.5,
) -> dict[str, Any]:
    """POST JSON, retrying timeouts and transient HTTP statuses.

    A retry is only attempt-level: the caller never sees a partial response,
    and non-retryable statuses fail immediately. Backoff honours Retry-After
    when the provider sends it.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    attempt = 1
    while True:
        try:
            response = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
        except httpx.TimeoutException:
            error = LLMError(f"request to {url} timed out", retryable=True)
            retry_after = None
        except httpx.TransportError as exc:
            error = LLMError(f"transport error calling {url}: {exc}", retryable=True)
            retry_after = None
        else:
            if response.status_code < 400:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMError(
                        f"response from {url} is not JSON", status=response.status_code
                    ) from exc
                if not isinstance(data, dict):
                    raise LLMError(f"response from {url} is not a JSON object")
                return data
            retry_after = parse_retry_after(response.headers.get("retry-after"))
            error = LLMError(
                f"HTTP {response.status_code} from {url}: {_error_message(response)}",
                retryable=response.status_code in RETRYABLE_STATUS,
                retry_after_s=retry_after,
                status=response.status_code,
            )
            if not error.retryable:
                raise error
        if attempt >= max_attempts:
            raise error
        delay = retry_after if retry_after is not None else backoff_s * (2 ** (attempt - 1))
        await asyncio.sleep(min(delay, 30.0))
        attempt += 1
