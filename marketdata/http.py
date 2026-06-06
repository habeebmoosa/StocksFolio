"""Shared HTTP client for data providers: sane defaults, UA, light retry."""

from __future__ import annotations

import os
import time

import httpx

# SEC fair-access requires a descriptive User-Agent with contact info.
DEFAULT_UA = os.getenv(
    "SEC_USER_AGENT", "StocksFolio/1.0 (educational; contact: stocksfolio@example.com)"
)

_RETRYABLE = {429, 500, 502, 503, 504}


def get(url: str, *, params: dict | None = None, headers: dict | None = None,
        timeout: float = 30.0, retries: int = 2, backoff: float = 1.5) -> httpx.Response:
    """GET with a descriptive UA and light retry on transient errors.

    Raises ``httpx.HTTPStatusError`` on non-retryable 4xx/5xx after retries.
    """
    hdrs = {"User-Agent": DEFAULT_UA, "Accept-Encoding": "gzip, deflate"}
    if headers:
        hdrs.update(headers)

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                resp = client.get(url, params=params, headers=hdrs)
            if resp.status_code in _RETRYABLE and attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            resp.raise_for_status()
            return resp
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError("unreachable")


def get_json(url: str, **kwargs) -> dict:
    return get(url, **kwargs).json()


def get_text(url: str, **kwargs) -> str:
    return get(url, **kwargs).text


__all__ = ["get", "get_json", "get_text", "DEFAULT_UA"]
