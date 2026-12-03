"""Access verdict rules for per-face classifier and identity results."""
from __future__ import annotations

from typing import Any

from gateway.config import CONFIDENCE_THRESHOLD


def decide_verdict(
    identity_result: dict[str, Any] | None,
    mask_result: dict[str, Any] | None,
    head_cover_result: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if identity_result is None:
        reasons.append("identity_unavailable")
    elif identity_result["name"] == "unknown":
        reasons.append("unknown_identity")

    for key, result, missing_label in (
        ("mask", mask_result, "no_mask"),
        ("head_cover", head_cover_result, "no_cap"),
    ):
        if result is None:
            reasons.append(f"{key}_unavailable")
        elif result["confidence"] < CONFIDENCE_THRESHOLD:
            reasons.append(f"low_{key}_confidence")
        elif result["label"] == missing_label:
            reasons.append(missing_label)

    if any("unavailable" in reason or reason.startswith("low_") for reason in reasons):
        return "manual_check", reasons
    if "unknown_identity" in reasons:
        return "alert", reasons
    if "no_mask" in reasons or "no_cap" in reasons:
        return "non_compliant", reasons
    return "compliant", reasons
