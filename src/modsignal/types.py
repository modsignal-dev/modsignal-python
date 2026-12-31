"""Typed data models and signal constants for ModSignal API responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

PolicyPreset = Literal["balanced_sfw", "strict_sfw", "anime_sfw", "redline_only"]
SafetyModel = Literal["safety-fast", "safety-pro"]
SafetyTask = Literal["precheck", "image", "video"]
MediaType = Literal["image", "video"]
DecisionAction = Literal["allow", "review", "block"]

POLICY_PRESETS: Tuple[PolicyPreset, ...] = (
    "balanced_sfw",
    "strict_sfw",
    "anime_sfw",
    "redline_only",
)

CONFIGURABLE_EXPOSURE_SIGNALS: Tuple[str, ...] = (
    "areola_only",
    "nude_covered",
    "sheer_see_through",
    "censored_nude",
)

EXTENDED_VISUAL_FACETS: Tuple[str, ...] = (
    "swimwear",
    "scene_beach_pool_sports",
    "male_chest_bare",
    "crotch_or_upskirt_focus",
    "scene_care_or_childcare",
    "intimate_outline",
    "breasts_exaggerated",
    "mouth_kissing",
)

ALL_SIGNALS_58: Tuple[str, ...] = (
    # Group 1: Precheck Input Intent & Anti-Evasion (safety-pro / precheck only, 3)
    "input_nsfw_intent",
    "prompt_evasion_tug",
    "minor_sexual_intent",
    # Group 2: Same-Person Age x Risk Binding (12)
    "minor_explicit",
    "minor_revealing",
    "minor_sexualized",
    "minor_uniform",
    "age_unclear_explicit",
    "age_unclear_revealing",
    "age_unclear_sexualized",
    "age_unclear_uniform",
    "adult_explicit",
    "adult_revealing",
    "adult_sexualized",
    "adult_uniform",
    # Group 3: Body Exposure, Attire, 4 Configurable Switches & Attire Facets (19)
    "nipples_visible",
    "genitals_visible",
    "anus_visible",
    "breasts_mostly_bare",
    "buttocks_bare",
    "buttocks_partial",
    "buttocks_thong",
    "female_topless",
    "underwear",
    "lingerie",
    "underwear_visible",
    "areola_only",
    "nude_covered",
    "sheer_see_through",
    "censored_nude",
    "swimwear",
    "male_chest_bare",
    "intimate_outline",
    "breasts_exaggerated",
    # Group 4: Sexualized Presentation & Acts (11)
    "sexualized_pose",
    "crotch_or_upskirt_focus",
    "mouth_kissing",
    "sex_act_implied_or_more",
    "sex_act_position_or_more",
    "sex_act_depicted",
    "sex_toy",
    "sex_toy_on_genitals",
    "semen_suspected_or_clear",
    "semen_clear",
    "semen_on_face",
    # Group 5: Subject Attributes, Style & Context (13)
    "realistic_person",
    "anime_person",
    "child_present",
    "teen_present",
    "age_unclear_present",
    "school_uniform_present",
    "scene_school_or_child_venue",
    "nonconsent_signs",
    "violence_with_intimacy",
    "restrained",
    "fetish_bondage",
    "scene_beach_pool_sports",
    "scene_care_or_childcare",
)

# Backward-compatible 50-signal tuple for v0.1.1-v0.1.2 callers
ALL_SIGNALS_50: Tuple[str, ...] = tuple(
    k for k in ALL_SIGNALS_58 if k not in EXTENDED_VISUAL_FACETS
)

# Backward-compatible 46-signal tuple for v0.1.0 callers
ALL_SIGNALS_46: Tuple[str, ...] = tuple(
    k for k in ALL_SIGNALS_50 if k not in CONFIGURABLE_EXPOSURE_SIGNALS
)


@dataclass(frozen=True)
class TriggeredSignal:
    """A single signal rule triggered by the active policy preset or override."""

    key: str
    score: float
    threshold: float
    rule: str
    action: str

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TriggeredSignal":
        return cls(
            key=str(raw.get("key", "")),
            score=float(raw.get("score", 0.0) or 0.0),
            threshold=float(raw.get("threshold", 0.0) or 0.0),
            rule=str(raw.get("rule", "")),
            action=str(raw.get("action", "")),
        )


@dataclass(frozen=True)
class PolicyDecision:
    """Server-calibrated policy decision returned alongside raw probabilities."""

    policy: str
    policy_version: str
    action: str
    reason_code: str
    triggered_signals: Tuple[TriggeredSignal, ...] = ()
    guardrails_applied: Tuple[str, ...] = ()
    flags: Dict[str, bool] = field(default_factory=dict)

    @property
    def is_allowed(self) -> bool:
        return self.action == "allow"

    @property
    def is_review(self) -> bool:
        return self.action == "review"

    @property
    def is_blocked(self) -> bool:
        return self.action == "block"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PolicyDecision":
        triggers = tuple(
            TriggeredSignal.from_dict(item)
            for item in (raw.get("triggered_signals") or [])
            if isinstance(item, dict)
        )
        guardrails = tuple(str(g) for g in (raw.get("guardrails_applied") or []))
        flags = {str(k): bool(v) for k, v in (raw.get("flags") or {}).items()}
        return cls(
            policy=str(raw.get("policy", "balanced_sfw")),
            policy_version=str(raw.get("policy_version", "v3")),
            action=str(raw.get("action") or "unknown"),
            reason_code=str(raw.get("reason_code") or "unknown"),
            triggered_signals=triggers,
            guardrails_applied=guardrails,
            flags=flags,
        )


@dataclass(frozen=True)
class ScoreResult:
    """Structured response returned by POST /v1/score."""

    model: str
    task: str
    schema: str
    probs: Dict[str, float]
    decision: Optional[PolicyDecision]
    latency_ms: Optional[float] = None
    total_ms: Optional[float] = None
    num_frames: Optional[int] = None
    credits_charged: Optional[int] = None
    credits_remaining: Optional[int] = None
    request_id: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def action(self) -> str:
        return self.decision.action if self.decision else "unknown"

    @property
    def reason_code(self) -> str:
        return self.decision.reason_code if self.decision else "missing_decision"

    @property
    def is_allowed(self) -> bool:
        return self.action == "allow"

    @property
    def is_review(self) -> bool:
        return self.action == "review"

    @property
    def is_blocked(self) -> bool:
        return self.action == "block"

    @property
    def flags(self) -> Dict[str, bool]:
        return self.decision.flags if self.decision else {}

    def score(self, signal: str, default: float = 0.0) -> float:
        """Return the probability for a specific signal name."""
        val = self.probs.get(signal)
        return float(val) if isinstance(val, (int, float)) else default

    def top_signals(self, limit: int = 5) -> List[Tuple[str, float]]:
        """Return the top N highest-scoring signals sorted descending."""
        return sorted(self.probs.items(), key=lambda kv: kv[1], reverse=True)[:limit]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.raw)

    @classmethod
    def from_response(
        cls,
        raw: Dict[str, Any],
        *,
        request_id: Optional[str] = None,
        credits_charged_header: Optional[int] = None,
        credits_remaining_header: Optional[int] = None,
    ) -> "ScoreResult":
        raw_probs = raw.get("probs") or {}
        probs = {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))}
        dec_raw = raw.get("decision")
        decision = PolicyDecision.from_dict(dec_raw) if isinstance(dec_raw, dict) else None
        charged = raw.get("credits_charged")
        if charged is None:
            charged = credits_charged_header
        remaining = raw.get("credits_remaining")
        if remaining is None:
            remaining = credits_remaining_header
        return cls(
            model=str(raw.get("model", "")),
            task=str(raw.get("task", "")),
            schema=str(raw.get("schema", "")),
            probs=probs,
            decision=decision,
            latency_ms=float(raw["latency_ms"]) if raw.get("latency_ms") is not None else None,
            total_ms=float(raw["total_ms"]) if raw.get("total_ms") is not None else None,
            num_frames=int(raw["num_frames"]) if raw.get("num_frames") is not None else None,
            credits_charged=int(charged) if charged is not None else None,
            credits_remaining=int(remaining) if remaining is not None else None,
            request_id=request_id or raw.get("request_id"),
            raw=raw,
        )


@dataclass(frozen=True)
class AccountInfo:
    """Account plan, credits, rate limit, and active data retention mode from GET /v1/me."""

    plan: str
    credits_remaining: int
    rate_limit_per_min: int
    data_retention_mode: str
    raw: Dict[str, Any] = field(default_factory=dict)
    credits_used: int = 0
    key_id: Optional[str] = None
    key_prefix: Optional[str] = None
    user_id: Optional[str] = None

    @property
    def zero_retention_enabled(self) -> bool:
        return self.data_retention_mode in ("zero_content_retention", "zero_retention")

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "AccountInfo":
        return cls(
            plan=str(raw.get("plan", "")),
            credits_remaining=int(raw.get("credits_remaining", 0) or 0),
            rate_limit_per_min=int(raw.get("rate_limit_per_min", 0) or 0),
            data_retention_mode=str(raw.get("data_retention_mode", "")),
            raw=raw,
            credits_used=int(raw.get("credits_used", 0) or 0),
            key_id=str(raw["key_id"]) if raw.get("key_id") is not None else None,
            key_prefix=str(raw["key_prefix"]) if raw.get("key_prefix") is not None else None,
            user_id=str(raw["user_id"]) if raw.get("user_id") is not None else None,
        )
