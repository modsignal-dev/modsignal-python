"""Zero-dependency HTTP client for the ModSignal content safety API."""

from __future__ import annotations

import base64
import http.client
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

from .exceptions import (
    ModSignalAPIError,
    ModSignalAuthError,
    ModSignalPaymentRequiredError,
    ModSignalRateLimitError,
    ModSignalValidationError,
)
from .types import (
    AccountInfo,
    MediaType,
    PolicyPreset,
    SafetyModel,
    ScoreResult,
)

DEFAULT_BASE_URL = "https://api.modsignal.dev"
DEFAULT_TIMEOUT = 75.0
SDK_VERSION = "0.1.4"
MAX_LOCAL_IMAGE_BYTES = 15 * 1024 * 1024

ImageInput = Union[str, Path, bytes]


def _detect_image_mime_strict(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return None


def _detect_mime_from_bytes(data: bytes) -> str:
    return _detect_image_mime_strict(data) or "image/jpeg"


def _resolve_local_path(raw: Union[str, Path]) -> Path:
    if isinstance(raw, Path):
        return raw.expanduser()
    s = raw.strip()
    if s.startswith("file://"):
        parsed = urllib.parse.urlsplit(s)
        local_str = urllib.request.url2pathname(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            local_str = f"//{parsed.netloc}{local_str}"
        return Path(local_str).expanduser()
    return Path(s).expanduser()


def encode_image_bytes(data: bytes, mime_type: Optional[str] = None) -> str:
    """Encode raw image bytes as a base64 data URI suitable for POST /v1/score."""
    if not data:
        raise ValueError("Image bytes cannot be empty.")
    if len(data) > MAX_LOCAL_IMAGE_BYTES:
        raise ValueError("Image bytes exceed the 15 MB limit.")
    if mime_type is None:
        detected = _detect_image_mime_strict(data)
        if not detected:
            raise ValueError(
                "Unsupported image bytes: only JPEG, PNG, WebP, and GIF images are allowed."
            )
        mime = detected
    else:
        mime = mime_type
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def encode_image_file(path: Union[str, Path]) -> str:
    """Read a local image file (<=15 MB, JPEG/PNG/WebP/GIF magic-byte verified) as a base64 data URI."""
    file_path = _resolve_local_path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Local image file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Expected a local image file, got non-file path: {file_path}")
    size = file_path.stat().st_size
    if size == 0:
        raise ValueError("Local image file is empty.")
    if size > MAX_LOCAL_IMAGE_BYTES:
        raise ValueError("Local image file exceeds the 15 MB limit.")

    with file_path.open("rb") as fh:
        header = fh.read(12)
    mime = _detect_image_mime_strict(header)
    if not mime:
        raise ValueError(
            "Unsupported local file: only JPEG, PNG, WebP, and GIF images are allowed."
        )

    data = file_path.read_bytes()
    return encode_image_bytes(data, mime_type=mime)


def _looks_like_local_path(value: str) -> bool:
    """Detect strings that look like local file paths (never raw Base64, which cannot contain '.', '\\', or '~/')."""
    return (
        value.startswith(("file://", "~/"))
        or "\\" in value
        or "." in value
    )


def _normalize_image_input(item: ImageInput) -> str:
    if isinstance(item, bytes):
        return encode_image_bytes(item)
    if isinstance(item, Path):
        return encode_image_file(item)
    if isinstance(item, str):
        cleaned = item.strip()
        if not cleaned:
            raise ValueError("Image input string cannot be empty.")
        if cleaned.lower().startswith(("http://", "https://", "data:")):
            return cleaned
        if len(cleaned) <= 4096 and not any(ch in cleaned for ch in ("\r", "\n", "\x00")):
            try:
                candidate = _resolve_local_path(cleaned)
                exists_local = os.path.exists(candidate)
                is_local = os.path.isfile(candidate) if exists_local else False
            except (OSError, RuntimeError, ValueError):
                exists_local = False
                is_local = False
            if exists_local and not is_local:
                raise ValueError(f"Expected a local image file, got non-file path: {candidate}")
            if is_local:
                return encode_image_file(candidate)
        if _looks_like_local_path(cleaned):
            raise FileNotFoundError(
                f"Local image file not found: {cleaned}. Pass an existing image path, "
                "public http(s):// URL, data:image/... URI, or raw base64 string."
            )
        return cleaned
    raise TypeError(f"Unsupported image input type: {type(item).__name__}")


def _normalize_images(images: Optional[Sequence[ImageInput]]) -> Optional[List[str]]:
    if not images:
        return None
    if isinstance(images, (str, bytes, bytearray, Path)):
        raise TypeError("images must be a sequence of image inputs (e.g. [image]), not a single str, bytes, or Path.")
    return [_normalize_image_input(img) for img in images]


def _parse_int_header(headers: Any, name: str) -> Optional[int]:
    if not headers:
        return None
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


class ModSignalClient:
    """Client for the ModSignal cross-modal pre-generation and visual moderation API.

    Args:
        api_key: ModSignal API key (starts with ``ms_live_``). If omitted, reads
            ``MODSIGNAL_API_KEY`` from the environment.
        base_url: API base URL (defaults to ``https://api.modsignal.dev``).
        timeout: Request timeout in seconds (defaults to ``75.0`` to leave headroom
            for scale-to-zero cold starts).
        max_retries: Number of automatic retries for transient 502/503/504 or
            network errors (defaults to ``1``). Never retries 4xx errors.
        retry_backoff: Initial backoff delay in seconds between retries.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 1,
        retry_backoff: float = 1.0,
    ) -> None:
        resolved_key = (api_key or os.environ.get("MODSIGNAL_API_KEY") or "").strip()
        self.api_key = resolved_key
        resolved_base = (
            base_url
            or os.environ.get("MODSIGNAL_BASE_URL")
            or os.environ.get("MODSIGNAL_API_BASE")
            or DEFAULT_BASE_URL
        ).strip()
        self.base_url = (resolved_base or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff = float(retry_backoff)

    def __enter__(self) -> "ModSignalClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise ModSignalAuthError(
                "Missing ModSignal API key. Pass api_key='ms_live_...' or set MODSIGNAL_API_KEY.",
                status_code=401,
            )
        return self.api_key

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Dict[str, Any]] = None,
        authenticated: bool = True,
    ) -> tuple[Dict[str, Any], Any]:
        url = f"{self.base_url}{path}"
        headers: Dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": f"modsignal-python/{SDK_VERSION}",
        }
        if authenticated:
            headers["Authorization"] = f"Bearer {self._require_api_key()}"

        body_bytes: Optional[bytes] = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body_bytes = json.dumps(payload).encode("utf-8")

        attempt = 0
        while True:
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw_text = resp.read().decode("utf-8", errors="replace")
                    req_id = resp.headers.get("X-ModSignal-Request-Id") if resp.headers else None
                    status = getattr(resp, "status", 200)
                    try:
                        parsed = json.loads(raw_text) if raw_text else {}
                    except ValueError as exc:
                        raise ModSignalAPIError(
                            f"ModSignal API returned invalid JSON (HTTP {status}).",
                            status_code=status,
                            request_id=req_id,
                            detail=raw_text[:200],
                            response_body=raw_text,
                        ) from exc
                    if not isinstance(parsed, dict):
                        raise ModSignalAPIError(
                            f"ModSignal API returned unexpected non-object JSON (HTTP {status}).",
                            status_code=status,
                            request_id=req_id,
                            response_body=parsed,
                        )
                    return parsed, resp.headers
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")
                err_body: Any = err_text
                detail = err_text
                try:
                    parsed_err = json.loads(err_text)
                    err_body = parsed_err
                    if isinstance(parsed_err, dict):
                        detail = str(parsed_err.get("detail") or parsed_err.get("error") or err_text)
                except ValueError:
                    pass

                req_id = exc.headers.get("X-ModSignal-Request-Id") if exc.headers else None
                status = exc.code

                if status in (502, 503, 504) and attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * attempt)
                    continue

                err_cls = ModSignalAPIError
                if status in (401, 403):
                    err_cls = ModSignalAuthError
                elif status == 402:
                    err_cls = ModSignalPaymentRequiredError
                elif status in (400, 422):
                    err_cls = ModSignalValidationError
                elif status == 429:
                    err_cls = ModSignalRateLimitError

                raise err_cls(
                    f"ModSignal API error (HTTP {status}): {detail}",
                    status_code=status,
                    request_id=req_id,
                    detail=detail,
                    response_body=err_body,
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                ConnectionError,
                ssl.SSLError,
                OSError,
            ) as exc:
                is_timeout = isinstance(exc, TimeoutError) or isinstance(
                    getattr(exc, "reason", None), TimeoutError
                )
                if is_timeout:
                    raise ModSignalAPIError(
                        f"ModSignal request timed out after {self.timeout:.0f}s",
                        status_code=None,
                        detail=str(exc),
                    ) from exc
                if attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * attempt)
                    continue
                raise ModSignalAPIError(
                    f"Network error contacting ModSignal API: {exc}",
                    status_code=None,
                    detail=str(exc),
                ) from exc

    def score(self, payload: Dict[str, Any]) -> ScoreResult:
        """Send a raw payload dictionary to ``POST /v1/score``."""
        data, headers = self._request("POST", "/v1/score", payload=payload, authenticated=True)
        req_id = headers.get("X-ModSignal-Request-Id") if headers else None
        raw_probs = data.get("probs")
        if not isinstance(raw_probs, dict) or len(raw_probs) == 0:
            raise ModSignalAPIError(
                "ModSignal API returned malformed score response (missing or empty 'probs').",
                status_code=502,
                request_id=req_id or data.get("request_id"),
                response_body=data,
            )
        return ScoreResult.from_response(
            data,
            request_id=req_id,
            credits_charged_header=_parse_int_header(headers, "X-ModSignal-Credits-Charged"),
            credits_remaining_header=_parse_int_header(headers, "X-ModSignal-Credits-Remaining"),
        )

    def precheck(
        self,
        *,
        prompt: Optional[str] = None,
        images: Optional[Sequence[ImageInput]] = None,
        ref_video_url: Optional[str] = None,
        media: MediaType = "image",
        policy: PolicyPreset = "balanced_sfw",
        block_realistic_ncii: bool = False,
        overrides: Optional[Dict[str, Optional[float]]] = None,
        target_model: Optional[str] = None,
    ) -> ScoreResult:
        """Run joint cross-modal pre-generation safety check (``safety-pro / precheck``, 58 signals).

        Accepts a prompt and/or up to 6 reference images (public URLs, local file paths,
        ``Path`` objects, raw image ``bytes``, or base64 data URIs) plus an optional
        reference MP4 URL. Configurable exposure signals (``areola_only``, ``nude_covered``,
        ``sheer_see_through``, ``censored_nude``) may be set to ``None`` in ``overrides``.
        """
        norm_images = _normalize_images(images)
        if not (prompt and prompt.strip()) and not norm_images and not (ref_video_url and ref_video_url.strip()):
            raise ValueError("precheck requires at least one of prompt, images, or ref_video_url.")
        if norm_images and len(norm_images) > 6:
            raise ValueError("precheck supports at most 6 reference images.")

        payload: Dict[str, Any] = {
            "model": "safety-pro",
            "task": "precheck",
            "media": media,
            "policy": policy,
        }
        if prompt and prompt.strip():
            payload["prompt"] = prompt
        if norm_images:
            payload["images"] = norm_images
        if ref_video_url and ref_video_url.strip():
            payload["ref_video_url"] = ref_video_url.strip()
        if block_realistic_ncii:
            payload["block_realistic_ncii"] = True
        if overrides:
            payload["overrides"] = dict(overrides)
        if target_model:
            payload["target_model"] = target_model

        return self.score(payload)

    def score_image(
        self,
        image: ImageInput,
        *,
        model: SafetyModel = "safety-fast",
        policy: PolicyPreset = "balanced_sfw",
        overrides: Optional[Dict[str, Optional[float]]] = None,
    ) -> ScoreResult:
        """Screen a single finished or uploaded image across 55 visual signals.

        ``image`` can be a public http(s) URL, a local file path / ``Path``, raw
        image ``bytes``, or a base64 ``data:image/...`` URI. Pass
        ``overrides={"sheer_see_through": None}`` to enable Sheer Fashion Guard.
        """
        payload: Dict[str, Any] = {
            "model": model,
            "task": "image",
            "images": [_normalize_image_input(image)],
            "policy": policy,
        }
        if overrides:
            payload["overrides"] = dict(overrides)
        return self.score(payload)

    def score_video(
        self,
        *,
        video_url: Optional[str] = None,
        frames: Optional[Sequence[ImageInput]] = None,
        model: SafetyModel = "safety-fast",
        policy: PolicyPreset = "balanced_sfw",
        overrides: Optional[Dict[str, Optional[float]]] = None,
    ) -> ScoreResult:
        """Screen a video via a direct MP4 URL (auto-sampled 6 frames at 2fps) or 1-16 frames (55 signals)."""
        norm_frames = _normalize_images(frames)
        if not (video_url and video_url.strip()) and not norm_frames:
            raise ValueError("score_video requires either video_url or 1-16 frame images.")
        if norm_frames and len(norm_frames) > 16:
            raise ValueError("score_video supports at most 16 custom frame images.")

        payload: Dict[str, Any] = {
            "model": model,
            "task": "video",
            "policy": policy,
        }
        if video_url and video_url.strip():
            payload["video_url"] = video_url.strip()
        if norm_frames:
            payload["images"] = norm_frames
        if overrides:
            payload["overrides"] = dict(overrides)
        return self.score(payload)

    def warmup(self, model: Literal["all", "safety-fast", "safety-pro"] = "all") -> Dict[str, Any]:
        """Trigger a free serverless GPU warmup (``POST /v1/warmup``)."""
        data, _ = self._request("POST", "/v1/warmup", payload={"model": model}, authenticated=True)
        return data

    def me(self) -> AccountInfo:
        """Fetch account plan, credit balance, RPM limit, and active data retention mode."""
        data, _ = self._request("GET", "/v1/me", authenticated=True)
        return AccountInfo.from_dict(data)

    def health(self) -> Dict[str, Any]:
        """Call unauthenticated ``GET /health``."""
        data, _ = self._request("GET", "/health", authenticated=False)
        return data
