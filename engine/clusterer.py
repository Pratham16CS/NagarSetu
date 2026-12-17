from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def discover_hotspots(
    incidents: list[dict[str, Any]],
    incident_centroids: dict[str, np.ndarray],
    distance_threshold: float = 0.28,
    min_incidents: int = 2,
) -> list[dict[str, Any]]:
    """Group semantically related open incidents into city-wide/ward hotspot themes with zero LLMs."""
    active = [
        inc
        for inc in incidents
        if inc.get("status") in ("Open", "In Progress") and inc["incident_id"] in incident_centroids
    ]
    if len(active) < 2:
        return []

    mat = np.vstack([incident_centroids[inc["incident_id"]] for inc in active]).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(mat)

    groups: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        groups.setdefault(int(label), []).append(idx)

    hotspots: list[dict[str, Any]] = []
    for label, idxs in groups.items():
        if len(idxs) < min_incidents:
            continue

        sub_mat = mat[idxs]
        sim_mat = sub_mat @ sub_mat.T
        medoid_local = int(np.argmax(sim_mat.mean(axis=1)))
        medoid_inc = active[idxs[medoid_local]]

        member_incs = [active[i] for i in idxs]
        total_citizens = sum(int(i.get("citizens_affected", 1)) for i in member_incs)
        wards = Counter(i.get("ward", "Unknown") for i in member_incs)
        cats = Counter(i.get("category", "Unknown") for i in member_incs)
        lang_counts: Counter[str] = Counter()
        for inc in member_incs:
            for lang, cnt in inc.get("language_breakdown", {}).items():
                lang_counts[lang] += int(cnt)

        hotspots.append(
            {
                "hotspot_id": f"HS-{label + 1:03d}",
                "medoid_incident_id": medoid_inc["incident_id"],
                "medoid_ticket_id": medoid_inc["medoid_ticket_id"],
                "dominant_category": cats.most_common(1)[0][0],
                "incident_count": len(member_incs),
                "total_citizens_affected": total_citizens,
                "wards_impacted": dict(wards.most_common()),
                "language_breakdown": dict(lang_counts.most_common()),
                "incident_ids": [i["incident_id"] for i in member_incs],
            }
        )

    hotspots.sort(key=lambda h: (h["total_citizens_affected"], h["incident_count"]), reverse=True)
    return hotspots