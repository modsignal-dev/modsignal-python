"""Exception hierarchy for the ModSignal Python SDK."""

from __future__ import annotations

from typing import Any, Optional


class ModSignalError(Exception):
    """Base exception for all ModSignal SDK errors."""


class ModSignalAPIError(ModSignalError):
    """Raised when the ModSignal API returns a non-2xx HTTP status or fails to respond."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        request_id: Optional[str] = None,
        detail: Optional[str] = None,
        response_body: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.detail = detail or message
        self.response_body = response_body


class ModSignalAuthError(ModSignalAPIError):
    """Raised on HTTP 401/403 authentication or authorization failures."""


class ModSignalPaymentRequiredError(ModSignalAPIError):
    """Raised on HTTP 402 when account credits are exhausted."""


class ModSignalValidationError(ModSignalAPIError):
    """Raised on HTTP 400/422 invalid payload or SSRF/format validation errors."""


class ModSignalRateLimitError(ModSignalAPIError):
    """Raised on HTTP 429 rate-limit or daily free-tier quota exhaustion."""
