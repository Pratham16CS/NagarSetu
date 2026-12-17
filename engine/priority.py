from __future__ import annotations

from typing import Any


def compute_priority(
    base_weight: int,
    duration_days: int | None = None,
    citizens_affected: int = 1,
    total_upvotes: int = 0,
) -> tuple[int, str, dict[str, int]]:
    """Deterministic priority scoring (zero AI models)."""
    dur_bonus = min((duration_days or 0) * 3, 15)
    crowd_bonus = min(max(citizens_affected, 1) * 5, 30)
    upvote_bonus = min(max(total_upvotes, 0) // 5, 10)

    total = int(base_weight + dur_bonus + crowd_bonus + upvote_bonus)

    if total >= 65:
        level = "Critical"
    elif total >= 50:
        level = "High"
    elif total >= 35:
        level = "Medium"
    else:
        level = "Low"

    breakdown = {
        "base_severity": int(base_weight),
        "duration_bonus": int(dur_bonus),
        "crowd_bonus": int(crowd_bonus),
        "upvote_bonus": int(upvote_bonus),
        "total_score": total,
    }
    return total, level, breakdown