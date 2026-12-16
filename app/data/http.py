"""Small HTTP helpers: retry/backoff, request pacing and a TTL cache."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import requests

from app.data.errors import AuthError, MalformedResponse, ProviderUnavailable, RateLimitError


class RequestPacer:
    """Process-wide minimum gap between requests so parallel workers never burst."""

    def __init__(self, max_per_second: float):
        self.min_gap = 1.0 / max_per_second if max_per_second > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if not self.min_gap:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.min_gap
        delay = slot - now
        if delay > 0:
            time.sleep(delay)


class RequestStats:
    """Thread-safe counters surfaced in the dashboard diagnostics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self.calls = 0
            self.retries = 0
            self.failures = 0
            self.total_seconds = 0.0
            self.last_success: float | None = None
            self.last_error: str | None = None

    def record(self, seconds: float, ok: bool, retries: int, error: str | None = None) -> None:
        with self._lock:
            self.calls += 1
            self.retries += retries
            self.total_seconds += seconds
            if ok:
                self.last_success = time.time()
            else:
                self.failures += 1
                self.last_error = error

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg = self.total_seconds / self.calls if self.calls else 0.0
            return {
                "calls": self.calls,
                "retries": self.retries,
                "failures": self.failures,
                "avg_latency_ms": round(avg * 1000, 1),
                "last_success": self.last_success,
                "last_error": self.last_error,
            }


def get_with_retry(
    session: requests.Session,
    url: str,
    *,
    headers: dict[str, str],
    params: dict | None,
    timeout: float,
    pacer: RequestPacer | None = None,
    stats: RequestStats | None = None,
    max_retries: int = 3,
    backoff: float = 0.6,
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """GET with clear error categories.

    401/403 fail immediately (retrying a bad token never helps). 429, 5xx and
    network errors are retried with exponential backoff, honouring Retry-After.
    """
    attempt = 0
    started = time.monotonic()
    while True:
        if pacer:
            pacer.wait()
        try:
            response = session.get(url, headers=headers, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if attempt >= max_retries:
                _record(stats, started, False, attempt, f"network: {type(exc).__name__}")
                raise ProviderUnavailable(f"Network error calling {url}: {type(exc).__name__}") from exc
            attempt += 1
            sleep(backoff * 2 ** (attempt - 1))
            continue

        status = response.status_code
        if status in (401, 403):
            _record(stats, started, False, attempt, f"auth {status}")
            raise AuthError(
                f"HTTP {status}: token rejected or expired. Generate a new INDstocks token and set INDSTOCKS_TOKEN."
            )
        if status == 429 or status >= 500:
            if attempt >= max_retries:
                _record(stats, started, False, attempt, f"http {status}")
                if status == 429:
                    raise RateLimitError("HTTP 429: provider rate limit hit after retries")
                raise ProviderUnavailable(f"HTTP {status} from provider after retries")
            attempt += 1
            retry_after = response.headers.get("Retry-After")
            try:
                wait = float(retry_after) if retry_after else backoff * 2 ** (attempt - 1)
            except ValueError:
                wait = backoff * 2 ** (attempt - 1)
            sleep(min(wait, 10.0))
            continue
        if status >= 400:
            _record(stats, started, False, attempt, f"http {status}")
            raise MalformedResponse(f"HTTP {status}: {response.text[:200]}")
        _record(stats, started, True, attempt)
        return response


def _record(stats: RequestStats | None, started: float, ok: bool, retries: int, error: str | None = None) -> None:
    if stats is not None:
        stats.record(time.monotonic() - started, ok, retries, error)


def json_or_raise(response: requests.Response) -> dict:
    try:
        payload = response.json()
    except ValueError as exc:
        raise MalformedResponse("Provider returned non-JSON payload") from exc
    if not isinstance(payload, dict):
        raise MalformedResponse("Provider returned unexpected JSON shape")
    return payload


class TTLCache:
    """Tiny thread-safe TTL cache shared across provider instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[Any, tuple[float, Any]] = {}

    def get(self, key: Any, ttl: float) -> Any | None:
        with self._lock:
            item = self._data.get(key)
        if item and time.time() - item[0] < ttl:
            return item[1]
        return None

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.time(), value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
