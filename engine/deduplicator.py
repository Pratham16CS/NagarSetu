from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import numpy as np

CANONICAL_REGIONS = {
    "vinoba": "Vinoba Bhave Nagar",
    "vinoba bhave nagar": "Vinoba Bhave Nagar",
    "nehru": "Nehru Nagar",
    "nehru nagar": "Nehru Nagar",
    "antop": "Antop Hill",
    "antop hill": "Antop Hill",
    "saki": "Saki Naka",
    "saki naka": "Saki Naka",
    "saki naka junction": "Saki Naka",
    "sakinaka": "Saki Naka",
    "vile": "Vile Parle West",
    "vile parle west": "Vile Parle West",
    "kings": "Kings Circle",
    "kings circle": "Kings Circle",
    "dadar": "Dadar East",
    "dadar east": "Dadar East",
}


def canonical_region(locality: str | None) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9 ]+", " ", str(locality or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return "Unspecified"
    return CANONICAL_REGIONS.get(cleaned.lower(), cleaned)


def parse_timestamp(ts: str) -> datetime:
    cleaned = str(ts).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.replace(tzinfo=None)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(cleaned, fmt)
            except ValueError:
                continue
    return datetime.now()


def find_duplicate_incident(
    ticket_vec: np.ndarray,
    ward: str,
    category: str,
    created_at: str,
    incidents: list[dict[str, Any]],
    incident_centroids: dict[str, np.ndarray],
    subcategory: str | None = None,
    locality: str = "",
    tau_dup: float = 0.47,
    time_window_days: int = 7,
    enforce_time_window: bool = True,
    enforce_subcategory: bool = True,
    enforce_locality: bool = True,
    allow_resolved: bool = True,
) -> tuple[dict[str, Any] | None, float]:
    """
    Precision-first 6-gate duplicate matcher operating on ABTT-1 L2-normalized vectors:
      1. Geographic Ward Gate (exact ward match)
      2. Canonical Region / Locality Gate (blocks cross-neighborhood merges)
      3. Category Gate (exact category match)
      4. Subcategory Gate (separates Waterlogging vs Open Manhole vs Choked Drain)
      5. Fixed Temporal Gate (anchored to incident `created_at` to prevent snowball drift)
      6. Semantic Cosine Gate in ABTT-1 space (>= `tau_dup`)
    """
    if category == "Unclassified / Out-of-Scope" or not incidents:
        return None, 0.0

    q = ticket_vec.astype(np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm

    t_dt = parse_timestamp(created_at)
    t_reg = canonical_region(locality)
    best_inc: dict[str, Any] | None = None
    best_sim = -1.0

    for inc in incidents:
        if not allow_resolved and inc.get("unsolved_count", 0) <= 0:
            continue
        if inc.get("ward") != ward:
            continue
        if inc.get("category") != category:
            continue
        if enforce_subcategory and subcategory and inc.get("subcategory") != subcategory:
            continue
        if enforce_locality and t_reg != "Unspecified":
            inc_reg = canonical_region(inc.get("region") or inc.get("locality"))
            if inc_reg != "Unspecified" and inc_reg != t_reg:
                continue

        if enforce_time_window:
            anchor_dt = parse_timestamp(inc.get("created_at", created_at))
            if abs((t_dt - anchor_dt).total_seconds()) > time_window_days * 86400:
                continue

        centroid = incident_centroids.get(inc["incident_id"])
        if centroid is None:
            continue

        sim = float(np.dot(centroid, q))
        if sim > best_sim:
            best_sim = sim
            best_inc = inc

    if best_inc is not None and best_sim >= tau_dup:
        return best_inc, round(best_sim, 4)

    return None, round(max(best_sim, 0.0), 4)


def update_running_centroid(
    current_centroid: np.ndarray,
    current_count: int,
    new_vec: np.ndarray,
) -> np.ndarray:
    combined = current_centroid.astype(np.float32) * float(current_count) + new_vec.astype(np.float32)
    norm = float(np.linalg.norm(combined))
    if norm == 0.0 or not np.isfinite(norm):
        return current_centroid.astype(np.float32)
    return (combined / norm).astype(np.float32)


def recompute_centroid_and_medoid(
    ticket_ids: list[str],
    ticket_vec_map: dict[str, np.ndarray],
) -> tuple[np.ndarray, str]:
    vecs = np.vstack([ticket_vec_map[tid] for tid in ticket_ids]).astype(np.float32)
    mean_vec = vecs.mean(axis=0)
    norm = float(np.linalg.norm(mean_vec))
    centroid = (mean_vec / norm if norm > 0 else mean_vec).astype(np.float32)

    if len(ticket_ids) == 1:
        return centroid, ticket_ids[0]

    sim_matrix = vecs @ vecs.T
    medoid_idx = int(np.argmax(sim_matrix.mean(axis=1)))
    return centroid, ticket_ids[medoid_idx]