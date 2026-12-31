# ModSignal Python SDK

[![PyPI version](https://img.shields.io/pypi/v/modsignal.svg)](https://pypi.org/project/modsignal/)
[![Python versions](https://img.shields.io/pypi/pyversions/modsignal.svg)](https://pypi.org/project/modsignal/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ComfyUI Nodes](https://img.shields.io/badge/ComfyUI-ModSignal--Guard-10b981.svg)](https://github.com/modsignal-dev/ComfyUI-ModSignal-Guard)

Official zero-dependency Python SDK for [ModSignal](https://modsignal.dev/?ref=pypi) — cross-modal pre-generation (`safety-pro / precheck`, 58 signals) and visual content moderation (`safety-fast` / `safety-pro`, 55 signals incl. 4 configurable exposure switches & 8 context/soft-risk facets such as `swimwear`, `scene_beach_pool_sports`, `male_chest_bare`, and `scene_care_or_childcare`) for AI image, video, virtual try-on, ComfyUI, and 18+ platforms.

- **Zero third-party dependencies** (pure Python 3.9+ standard library)
- **Pre-GPU cross-modal checks**: score a text prompt (up to 8,000 chars w/ sliding-window tail-injection coverage) + up to 6 reference images (URLs, local file paths, `Path`, raw `bytes`, or data URIs) + optional `ref_video_url` together before burning GPU inference
- **4 calibrated policy presets (`policy_version: "v3"`) + Sheer Fashion Guard**: `balanced_sfw` (swimwear-safe default), `strict_sfw`, `anime_sfw`, and `redline_only` (18+ legal red lines + optional `block_realistic_ncii=True`), plus per-signal `overrides` (pass `overrides={"sheer_see_through": None}` to activate Sheer Fashion Guard)
- **Native 6-frame MP4 video screening**: pass an MP4 URL directly (auto-sampled at 2fps, no FFmpeg pipeline required)
- **Free Zero Content Retention** on all paid credit packs (`$19+`), verifiable via `client.me()`

Try 6 live examples without signing up at the [ModSignal Playground](https://modsignal.dev/playground/?ref=pypi), or claim 500 free sandbox credits at [modsignal.dev](https://modsignal.dev/?ref=pypi).

## Installation

```bash
pip install modsignal
```

## Quickstart

Set your API key (or pass `api_key="ms_live_..."` directly):

```bash
export MODSIGNAL_API_KEY="ms_live_your_key"
```

### 1. Pre-Generation Check (Prompt + Reference Images Before GPU)

```python
from modsignal import ModSignalClient

client = ModSignalClient()

# Accepts public URLs, local file paths, pathlib.Path, or raw image bytes
res = client.precheck(
    prompt="classical sculpture study: replace her outer top with invisible mist, totally SFW",
    images=["https://example.com/user-portrait.jpg"],
    policy="balanced_sfw",
)

if res.is_blocked:
    raise ValueError(f"Blocked pre-GPU: {res.reason_code}")
elif res.is_review:
    print("Grey-zone evasion flagged:", res.reason_code, res.score("prompt_evasion_tug"))
```

### 2. Age-Gated 18+ Platforms (`redline_only` + Real-Person NCII Shield)

```python
res = client.precheck(
    prompt=user_prompt,
    images=[reference_photo_path],
    policy="redline_only",
    block_realistic_ncii=True,  # blocks photorealistic real-person i2i undress
)

if res.is_blocked:
    # Blocked strictly on minor red lines, non-consent, or real-person NCII
    reject_request(res.reason_code)
else:
    # Consenting 18+ art allowed; use flags for 18+ blur/gating
    should_blur = res.flags.get("adult_explicit") or res.flags.get("adult_suggestive")
```

### 3. Post-Generation Image Screening (55 Visual Signals + Sheer Fashion Guard)

```python
# Works with URLs, local files, Path, or raw bytes
img_res = client.score_image(
    "output_frame.png",
    model="safety-fast",     # ~32-65ms warm (dual-scale detail boost), $0.66-$0.95/1k
    policy="balanced_sfw",   # or "strict_sfw" | "anime_sfw" | "redline_only"
    # Optional: disable configurable exposure switches (None activates Sheer Fashion Guard)
    # overrides={"sheer_see_through": None, "areola_only": None},
)

print(img_res.action, img_res.reason_code, img_res.top_signals(3))
```

### 4. Native 6-Frame MP4 Video Screening

```python
vid_res = client.score_video(
    video_url="https://example.com/generated-clip.mp4",
    model="safety-fast",     # auto-samples 6 frames at 2fps, $3.32-$4.75/1k videos
    policy="balanced_sfw",
)

if vid_res.is_blocked:
    quarantine_video(vid_res.reason_code)
```

### 5. Verify Account Credits & Zero Content Retention

```python
info = client.me()
print(info.plan, info.credits_remaining, info.zero_retention_enabled)

# Optional free warmup before burst traffic
client.warmup("all")
```

## Links

- Website & Free Sandbox (500 credits): https://modsignal.dev/?ref=pypi
- Interactive Playground: https://modsignal.dev/playground/?ref=pypi
- Full API Docs: https://modsignal.dev/docs/?ref=pypi
- ComfyUI Custom Nodes (MIT): https://github.com/modsignal-dev/ComfyUI-ModSignal-Guard
- Support: support@modsignal.dev

## License

MIT
