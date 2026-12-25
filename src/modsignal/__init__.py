"""Official zero-dependency Python SDK for ModSignal."""

from .client import (
    DEFAULT_BASE_URL,
    SDK_VERSION,
    ModSignalClient,
    encode_image_bytes,
    encode_image_file,
)
from .exceptions import (
    ModSignalAPIError,
    ModSignalAuthError,
    ModSignalError,
    ModSignalPaymentRequiredError,
    ModSignalRateLimitError,
    ModSignalValidationError,
)
from .types import (
    ALL_SIGNALS_46,
    ALL_SIGNALS_50,
    CONFIGURABLE_EXPOSURE_SIGNALS,
    POLICY_PRESETS,
    AccountInfo,
    PolicyDecision,
    ScoreResult,
    TriggeredSignal,
)

__version__ = SDK_VERSION

__all__ = [
    "ALL_SIGNALS_46",
    "ALL_SIGNALS_50",
    "CONFIGURABLE_EXPOSURE_SIGNALS",
    "DEFAULT_BASE_URL",
    "POLICY_PRESETS",
    "AccountInfo",
    "ModSignalAPIError",
    "ModSignalAuthError",
    "ModSignalClient",
    "ModSignalError",
    "ModSignalPaymentRequiredError",
    "ModSignalRateLimitError",
    "ModSignalValidationError",
    "PolicyDecision",
    "ScoreResult",
    "TriggeredSignal",
    "__version__",
    "encode_image_bytes",
    "encode_image_file",
]
