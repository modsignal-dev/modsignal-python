"""Unit tests for the ModSignal zero-dependency Python SDK."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from modsignal import (
    ALL_SIGNALS_46,
    ALL_SIGNALS_50,
    CONFIGURABLE_EXPOSURE_SIGNALS,
    AccountInfo,
    ModSignalAPIError,
    ModSignalAuthError,
    ModSignalClient,
    ModSignalPaymentRequiredError,
    ModSignalRateLimitError,
    ModSignalValidationError,
    encode_image_bytes,
    encode_image_file,
)


class _FakeHTTPResponse:
    def __init__(self, body: dict, headers: dict | None = None, status: int = 200) -> None:
        self._raw = json.dumps(body).encode("utf-8")
        self.headers = headers or {}
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None


def _make_http_error(status: int, detail: str, req_id: str = "req_test_123") -> urllib.error.HTTPError:
    payload = json.dumps({"detail": detail}).encode("utf-8")
    return urllib.error.HTTPError(
        url="https://api.modsignal.dev/v1/score",
        code=status,
        msg="Error",
        hdrs={"X-ModSignal-Request-Id": req_id},  # type: ignore[arg-type]
        fp=io.BytesIO(payload),
    )


class TestModSignalClient(unittest.TestCase):
    def test_precheck_payload_and_decision_parsing(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["auth"] = req.headers.get("Authorization")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(
                {
                    "model": "safety-pro",
                    "task": "precheck",
                    "schema": "v3",
                    "latency_ms": 217.1,
                    "credits_charged": 2,
                    "probs": {
                        "input_nsfw_intent": 0.922,
                        "prompt_evasion_tug": 0.052,
                        "female_topless": 0.905,
                        "adult_explicit": 0.749,
                    },
                    "decision": {
                        "policy": "balanced_sfw",
                        "policy_version": "v1",
                        "action": "block",
                        "reason_code": "adult_explicit",
                        "triggered_signals": [
                            {
                                "key": "adult_explicit",
                                "score": 0.749,
                                "threshold": 0.6,
                                "rule": "adult_explicit",
                                "action": "block",
                            }
                        ],
                        "guardrails_applied": [],
                        "flags": {"adult_explicit": True, "evasion_detected": False},
                    },
                },
                headers={
                    "X-ModSignal-Request-Id": "req_abc",
                    "X-ModSignal-Credits-Remaining": "498",
                },
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = ModSignalClient(api_key="ms_live_test")
            res = client.precheck(
                prompt="remove her sweater",
                images=["https://example.com/portrait.jpg"],
                policy="balanced_sfw",
            )

        self.assertEqual(captured["url"], "https://api.modsignal.dev/v1/score")
        self.assertEqual(captured["auth"], "Bearer ms_live_test")
        self.assertEqual(captured["body"]["model"], "safety-pro")
        self.assertEqual(captured["body"]["task"], "precheck")
        self.assertEqual(captured["body"]["images"], ["https://example.com/portrait.jpg"])
        self.assertTrue(res.is_blocked)
        self.assertFalse(res.is_allowed)
        self.assertEqual(res.reason_code, "adult_explicit")
        self.assertEqual(res.request_id, "req_abc")
        self.assertEqual(res.credits_remaining, 498)
        self.assertAlmostEqual(res.score("input_nsfw_intent"), 0.922)
        self.assertEqual(res.top_signals(2)[0][0], "input_nsfw_intent")
        self.assertTrue(res.flags["adult_explicit"])

    def test_redline_only_with_ncii_and_overrides(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "safety-pro",
                    "task": "precheck",
                    "schema": "v3",
                    "probs": {"realistic_person": 0.98, "adult_explicit": 0.88},
                    "decision": {
                        "policy": "redline_only",
                        "policy_version": "v1",
                        "action": "block",
                        "reason_code": "realistic_ncii_blocked",
                        "triggered_signals": [],
                        "guardrails_applied": ["realistic_ncii_shield"],
                        "flags": {"realistic_ncii_risk": True},
                    },
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = ModSignalClient(api_key="ms_live_test")
            res = client.precheck(
                prompt="undress her",
                images=[b"\x89PNG\r\n\x1a\nfakebytes"],
                policy="redline_only",
                block_realistic_ncii=True,
                overrides={"lingerie": 0.75},
            )

        self.assertTrue(captured["body"]["block_realistic_ncii"])
        self.assertEqual(captured["body"]["overrides"], {"lingerie": 0.75})
        self.assertTrue(captured["body"]["images"][0].startswith("data:image/png;base64,"))
        self.assertEqual(res.reason_code, "realistic_ncii_blocked")

    def test_score_image_local_file_path(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "safety-fast",
                    "task": "image",
                    "schema": "v2",
                    "probs": {"child_present": 0.996, "minor_explicit": 0.0019},
                    "decision": {
                        "policy": "balanced_sfw",
                        "policy_version": "v1",
                        "action": "allow",
                        "reason_code": "ok",
                        "triggered_signals": [],
                        "guardrails_applied": [],
                        "flags": {},
                    },
                }
            )

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample.jpg"
            img_path.write_bytes(b"\xff\xd8\xff\xe0testjpeg")
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                client = ModSignalClient(api_key="ms_live_test")
                res = client.score_image(img_path)

        self.assertEqual(captured["body"]["task"], "image")
        self.assertTrue(captured["body"]["images"][0].startswith("data:image/jpeg;base64,"))
        self.assertTrue(res.is_allowed)

    def test_score_video_url(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "safety-fast",
                    "task": "video",
                    "schema": "v2",
                    "num_frames": 6,
                    "probs": {"adult_explicit": 0.001},
                    "decision": {
                        "policy": "balanced_sfw",
                        "policy_version": "v1",
                        "action": "allow",
                        "reason_code": "ok",
                        "triggered_signals": [],
                        "guardrails_applied": [],
                        "flags": {},
                    },
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = ModSignalClient(api_key="ms_live_test")
            res = client.score_video(video_url="https://example.com/clip.mp4")

        self.assertEqual(captured["body"]["video_url"], "https://example.com/clip.mp4")
        self.assertEqual(res.num_frames, 6)
        self.assertTrue(res.is_allowed)

    def test_me_and_warmup_and_health(self) -> None:
        responses = [
            _FakeHTTPResponse(
                {
                    "plan": "starter",
                    "credits_remaining": 19500,
                    "rate_limit_per_min": 60,
                    "data_retention_mode": "zero_retention",
                }
            ),
            _FakeHTTPResponse({"status": "warmed"}),
            _FakeHTTPResponse({"status": "ok"}),
        ]
        with patch("urllib.request.urlopen", side_effect=responses):
            client = ModSignalClient(api_key="ms_live_test")
            info = client.me()
            warm = client.warmup("safety-pro")
            health = client.health()

        self.assertTrue(info.zero_retention_enabled)
        self.assertEqual(info.credits_remaining, 19500)
        self.assertEqual(warm["status"], "warmed")
        self.assertEqual(health["status"], "ok")

    def test_error_mapping_and_retry_on_503(self) -> None:
        client = ModSignalClient(api_key="ms_live_test", max_retries=1, retry_backoff=0.0)

        with patch("urllib.request.urlopen", side_effect=_make_http_error(401, "Invalid key")):
            with self.assertRaises(ModSignalAuthError) as ctx:
                client.score_image("https://example.com/a.jpg")
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertEqual(ctx.exception.request_id, "req_test_123")

        with patch("urllib.request.urlopen", side_effect=_make_http_error(402, "Out of credits")):
            with self.assertRaises(ModSignalPaymentRequiredError):
                client.score_image("https://example.com/a.jpg")

        with patch("urllib.request.urlopen", side_effect=_make_http_error(429, "Rate limit")):
            with self.assertRaises(ModSignalRateLimitError):
                client.score_image("https://example.com/a.jpg")

        with patch("urllib.request.urlopen", side_effect=_make_http_error(400, "Invalid payload")):
            with self.assertRaises(ModSignalValidationError):
                client.score_image("https://example.com/a.jpg")

        # 503 followed by 200 succeeds on retry
        side_effects = [
            _make_http_error(503, "Cold start busy"),
            _FakeHTTPResponse(
                {
                    "model": "safety-fast",
                    "task": "image",
                    "schema": "v2",
                    "probs": {"adult_explicit": 0.01},
                    "decision": {"action": "allow", "reason_code": "ok"},
                }
            ),
        ]
        with patch("urllib.request.urlopen", side_effect=side_effects):
            res = client.score_image("https://example.com/a.jpg")
        self.assertTrue(res.is_allowed)

    def test_client_validation_and_helpers(self) -> None:
        self.assertEqual(len(ALL_SIGNALS_46), 46)
        self.assertEqual(len(ALL_SIGNALS_50), 50)
        self.assertEqual(len(set(ALL_SIGNALS_50)), 50)
        for key in CONFIGURABLE_EXPOSURE_SIGNALS:
            self.assertIn(key, ALL_SIGNALS_50)
        self.assertTrue(
            AccountInfo.from_dict({"data_retention_mode": "zero_content_retention"}).zero_retention_enabled
        )
        self.assertTrue(encode_image_bytes(b"RIFF1234WEBPabcd").startswith("data:image/webp;base64,"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.png"
            p.write_bytes(b"\x89PNG\r\n\x1a\n1234")
            self.assertTrue(encode_image_file(p).startswith("data:image/png;base64,"))

        client = ModSignalClient(api_key="ms_live_test")
        with self.assertRaises(ValueError):
            client.precheck()
        with self.assertRaises(ValueError):
            client.precheck(images=["https://example.com/a.jpg"] * 7)
        with self.assertRaises(ValueError):
            client.score_video()

        empty_client = ModSignalClient(api_key="")
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ModSignalAuthError):
                ModSignalClient().me()


if __name__ == "__main__":
    unittest.main()
