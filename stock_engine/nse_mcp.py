"""Client for NSE's two official MCP servers (plain JSON-RPC over HTTPS, no login)."""
from __future__ import annotations

import json
import threading
import time

import requests

BHAVCOPY = "https://mcp.nseindia.in/bhavcopy/cm/mcp"  # end-of-day history, about 5 years
MARKET = "https://mcp.nseindia.in/cmmkt/mcp"  # current session, refreshed every 1-5 minutes


class NseError(RuntimeError):
    """The server could not be reached, or a tool reported a failure."""


class NseClient:
    def __init__(self, max_per_second: float = 5.0, retries: int = 4, timeout: float = 60):
        self._gap = 1.0 / max_per_second
        self._retries = retries
        self._timeout = timeout
        self._lock = threading.Lock()
        self._next = 0.0
        self._local = threading.local()

    def _pace(self) -> None:
        with self._lock:
            slot = max(time.monotonic(), self._next)
            self._next = slot + self._gap
        time.sleep(max(0.0, slot - time.monotonic()))

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def _post(self, url: str, payload: dict) -> dict:
        error = "no attempt made"
        for attempt in range(self._retries + 1):
            if attempt:
                time.sleep(2 ** (attempt - 1))
            self._pace()
            try:
                response = self._session().post(
                    url,
                    json=payload,
                    headers={"Accept": "application/json, text/event-stream"},
                    timeout=self._timeout,
                )
            except requests.RequestException as exc:
                error = type(exc).__name__
                continue
            if response.status_code == 429 or response.status_code >= 500:
                error = f"HTTP {response.status_code}"
                continue
            if response.status_code != 200:
                raise NseError(f"HTTP {response.status_code} from {url}")
            try:
                return response.json()
            except ValueError:
                error = "a reply that was not JSON"
        raise NseError(f"{url} failed after {self._retries + 1} attempts: {error}")

    def call(self, url: str, tool: str, **arguments) -> dict:
        body = self._post(
            url,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            },
        )
        if "error" in body:
            raise NseError(f"{tool}: {body['error']}")
        result = body["result"]
        text = result["content"][0]["text"]
        if result.get("isError"):
            raise NseError(f"{tool}: {text[:300]}")
        try:
            return json.loads(text)
        except ValueError as exc:
            raise NseError(f"{tool} returned text instead of data: {text[:300]}") from exc
