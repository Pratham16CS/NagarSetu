from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .embedder import Param2Embedder

ROUTING_INSTRUCTION = "Represent this municipal civic complaint for issue category classification:"


@dataclass
class SubcategoryCentroid:
    category: str
    subcategory: str
    department: str
    base_priority_weight: int
    centroid: np.ndarray


class TaxonomyRouter:
    """Margin-aware few-shot prototype router built strictly on Param 2 embeddings."""

    def __init__(
        self,
        taxonomy_path: str | Path = "data/taxonomy.json",
        embedder: Param2Embedder | None = None,
        tau_min: float = 0.50,
        tau_margin: float = 0.04,
    ) -> None:
        self.taxonomy_path = Path(taxonomy_path)
        self.embedder = embedder
        self.tau_min = tau_min
        self.tau_margin = tau_margin

        with open(self.taxonomy_path, "r", encoding="utf-8") as f:
            self.taxonomy = json.load(f)

        self.dept_lookup: dict[str, str] = {}
        self.weight_lookup: dict[str, int] = {}
        self.categories: list[str] = []
        self.centroids: list[SubcategoryCentroid] = []
        self._matrix: np.ndarray | None = None

        for dept in self.taxonomy["departments"]:
            cat = dept["category"]
            self.categories.append(cat)
            self.dept_lookup[cat] = dept["department"]
            for sub in dept["subcategories"]:
                self.weight_lookup[sub["name"]] = int(sub.get("base_priority_weight", 25))

    def build_centroids(self, embedder: Param2Embedder | None = None) -> None:
        emb = embedder or self.embedder
        if emb is None:
            raise ValueError("An embedder instance is required to compute taxonomy centroids.")

        all_anchors: list[str] = []
        slices: list[tuple[dict[str, Any], dict[str, Any], int, int]] = []
        cursor = 0
        for dept in self.taxonomy["departments"]:
            for sub in dept["subcategories"]:
                anchors = sub["anchors"]
                all_anchors.extend(anchors)
                slices.append((dept, sub, cursor, cursor + len(anchors)))
                cursor += len(anchors)

        anchor_vecs = emb.embed_texts(
            all_anchors,
            instruction=ROUTING_INSTRUCTION,
            operation="build_taxonomy_centroids",
        )

        self.centroids = []
        mat_rows = []
        for dept, sub, start, end in slices:
            mean_vec = anchor_vecs[start:end].mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroid = (mean_vec / norm if norm > 0 else mean_vec).astype(np.float32)
            self.centroids.append(
                SubcategoryCentroid(
                    category=dept["category"],
                    subcategory=sub["name"],
                    department=dept["department"],
                    base_priority_weight=int(sub.get("base_priority_weight", 25)),
                    centroid=centroid,
                )
            )
            mat_rows.append(centroid)

        self._matrix = np.vstack(mat_rows).astype(np.float32)

    def _ensure_ready(self) -> None:
        if self._matrix is None or not self.centroids:
            self.build_centroids()

    def get_department(self, category: str) -> str:
        return self.dept_lookup.get(category, "Central Manual Triage Desk")

    def get_base_weight(self, subcategory: str) -> int:
        return self.weight_lookup.get(subcategory, 20)

    def route_vector(self, vec: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        """Classify a pre-normalized complaint embedding vector."""
        self._ensure_ready()
        assert self._matrix is not None

        q = vec.astype(np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        scores = self._matrix @ q  # Exact cosine similarity
        order = np.argsort(scores)[::-1]

        top_items = []
        for idx in order[:top_k]:
            c = self.centroids[int(idx)]
            top_items.append(
                {
                    "category": c.category,
                    "subcategory": c.subcategory,
                    "department": c.department,
                    "score": round(float(scores[int(idx)]), 4),
                }
            )

        best = top_items[0]
        second = top_items[1] if len(top_items) > 1 else None
        margin = round(best["score"] - (second["score"] if second else 0.0), 4)

        if best["score"] < self.tau_min:
            return {
                "category": "Unclassified / Out-of-Scope",
                "subcategory": "Manual Triage",
                "department": "Central Manual Triage Desk",
                "routing_confidence": best["score"],
                "routing_margin": margin,
                "multi_department_flag": False,
                "secondary_department": None,
                "abstained": True,
                "top_matches": top_items,
            }

        # Flag ambiguity only when top-2 candidates sit close AND belong to different departments
        multi_dept = bool(
            second is not None
            and margin < self.tau_margin
            and second["category"] != best["category"]
        )

        return {
            "category": best["category"],
            "subcategory": best["subcategory"],
            "department": best["department"],
            "routing_confidence": best["score"],
            "routing_margin": margin,
            "multi_department_flag": multi_dept,
            "secondary_department": second["department"] if multi_dept and second else None,
            "secondary_category": second["category"] if multi_dept and second else None,
            "abstained": False,
            "top_matches": top_items,
        }

    def route_vectors_batch(self, matrix: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        return [self.route_vector(matrix[i], top_k=top_k) for i in range(matrix.shape[0])]