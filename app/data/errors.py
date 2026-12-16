"""Provider error categories shown in scan diagnostics."""
from __future__ import annotations


class ProviderError(RuntimeError):
    """Base class for market-data provider failures."""

    category = "provider_error"


class AuthError(ProviderError):
    """Token missing, expired or rejected (HTTP 401/403)."""

    category = "auth"


class RateLimitError(ProviderError):
    """Provider kept answering HTTP 429 after retries."""

    category = "rate_limit"


class ProviderUnavailable(ProviderError):
    """Network failure or HTTP 5xx after retries."""

    category = "unavailable"


class MalformedResponse(ProviderError):
    """Payload was not the JSON/CSV shape we expect."""

    category = "malformed"


class NoData(ProviderError):
    """Request succeeded but returned no usable rows."""

    category = "no_data"


def categorize(exc: BaseException) -> str:
    if isinstance(exc, ProviderError):
        return exc.category
    if isinstance(exc, KeyError):
        return "unknown_symbol"
    return "error"
