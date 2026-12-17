from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .clusterer import discover_hotspots
from .deduplicator import (
    canonical_region,
    find_duplicate_incident,
    parse_timestamp,
    recompute_centroid_and_medoid,
    update_running_centroid,
)
from .embedder import Param2Embedder
from .geometry import ABTTProjector
from .parser import parse_complaint_metadata
from .priority import compute_priority
from .router import TaxonomyRouter

UNSOLVED_STATUSES = {
    "Open",
    "In Progress",
    "Forwarded to MMRDA/PWD",
    "Forwarded to SWM dept",
}


class NagarSetuEngine:
    """
    Core zero-LLM multilingual municipal complaint intelligence engine.
    - Raw L2-normalized Param 2 vectors power routing & OOD abstention (tau_min=0.65).
    - ABTT-1 (mean-centered minus top-1 channel-format PC) vectors power 6-gate deduplication
      (tau_dup=0.47), cross-lingual search, hotspot clustering, and 2D PCA inspection.
    """

    def __init__(
        self,
        taxonomy_path: str | Path = "data/taxonomy.json",
        state_dir: str | Path = "data/state",
        tau_min: float = 0.65,
        tau_margin: float = 0.02,
        tau_dup: float = 0.47,
        time_window_days: int = 7,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.tickets_path = self.state_dir / "tickets.json"
        self.incidents_path = self.state_dir / "incidents.json"
        self.embeddings_path = self.state_dir / "embeddings.npy"
        self.ticket_order_path = self.state_dir / "ticket_ids.json"
        self.abtt_path = self.state_dir / "abtt_params.npz"

        self.tau_dup = tau_dup
        self.time_window_days = time_window_days

        self.embedder = Param2Embedder(
            cache_path=self.state_dir / "embed_cache.sqlite",
            audit_log_path=self.state_dir / "audit_log.jsonl",
        )
        self.router = TaxonomyRouter(
            taxonomy_path=taxonomy_path,
            embedder=self.embedder,
            tau_min=tau_min,
            tau_margin=tau_margin,
        )
        self.abtt = ABTTProjector(n_components=1)

        self.tickets: list[dict[str, Any]] = []
        self.incidents: list[dict[str, Any]] = []
        self.ticket_by_id: dict[str, dict[str, Any]] = {}
        self.ticket_vec_map: dict[str, np.ndarray] = {}  # Raw 2048-d vectors
        self.abtt_vec_map: dict[str, np.ndarray] = {}    # ABTT-1 2048-d vectors
        self.incident_centroids: dict[str, np.ndarray] = {}  # ABTT-1 incident centroids

        if self.tickets_path.exists() and self.embeddings_path.exists():
            self.load_state()

    def load_state(self) -> None:
        self.tickets = json.loads(self.tickets_path.read_text(encoding="utf-8"))
        self.incidents = json.loads(self.incidents_path.read_text(encoding="utf-8"))
        order = json.loads(self.ticket_order_path.read_text(encoding="utf-8"))
        mat = np.load(self.embeddings_path).astype(np.float32)

        if not self.abtt.load(self.abtt_path) and mat.shape[0] > 0:
            self.abtt.fit(mat)

        abtt_mat = self.abtt.transform(mat) if mat.shape[0] > 0 else mat

        self.ticket_by_id = {t["ticket_id"]: t for t in self.tickets}
        self.ticket_vec_map = {tid: mat[i].astype(np.float32) for i, tid in enumerate(order)}
        self.abtt_vec_map = {tid: abtt_mat[i].astype(np.float32) for i, tid in enumerate(order)}

        self.incident_centroids = {}
        for inc in self.incidents:
            if "region" not in inc:
                inc["region"] = canonical_region(inc.get("locality"))
            member_ids = [tid for tid in inc["linked_ticket_ids"] if tid in self.abtt_vec_map]
            if member_ids:
                centroid, _ = recompute_centroid_and_medoid(member_ids, self.abtt_vec_map)
                self.incident_centroids[inc["incident_id"]] = centroid

    def save_state(self) -> None:
        order = [t["ticket_id"] for t in self.tickets]
        if order:
            mat = np.vstack([self.ticket_vec_map[tid] for tid in order]).astype(np.float32)
        else:
            mat = np.empty((0, 0), dtype=np.float32)

        self.tickets_path.write_text(json.dumps(self.tickets, ensure_ascii=False, indent=2), encoding="utf-8")
        self.incidents_path.write_text(json.dumps(self.incidents, ensure_ascii=False, indent=2), encoding="utf-8")
        self.ticket_order_path.write_text(json.dumps(order, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(self.embeddings_path, mat)
        self.abtt.save(self.abtt_path)

    def _next_ticket_id(self) -> str:
        return f"NG-2026-{len(self.tickets) + 1:05d}"

    def _next_incident_id(self) -> str:
        existing_nums = []
        for inc in self.incidents:
            parts = str(inc["incident_id"]).split("-")
            if parts and parts[-1].isdigit():
                existing_nums.append(int(parts[-1]))
        nxt = (max(existing_nums) + 1) if existing_nums else 1
        return f"INC-2026-{nxt:04d}"

    def get_regions_for_ward(self, ward: str) -> list[str]:
        if ward == "All":
            regs = {i.get("region") or canonical_region(i.get("locality")) for i in self.incidents}
        else:
            regs = {
                i.get("region") or canonical_region(i.get("locality"))
                for i in self.incidents
                if i.get("ward") == ward
            }
        return sorted(r for r in regs if r)

    def _refresh_incident_metrics(self, inc: dict[str, Any]) -> None:
        members = [self.ticket_by_id[tid] for tid in inc["linked_ticket_ids"] if tid in self.ticket_by_id]
        if not members:
            return
        langs = Counter(t["detected_language"] for t in members)
        max_dur = max((t["extracted_duration_days"] or 0) for t in members) or None
        total_upvotes = sum(int(t.get("upvotes", 0)) for t in members)
        unsolved_cnt = sum(1 for t in members if t.get("is_unsolved", True))
        base_weight = self.router.get_base_weight(inc["subcategory"])
        score, level, breakdown = compute_priority(
            base_weight=base_weight,
            duration_days=max_dur,
            citizens_affected=len(members),
            total_upvotes=total_upvotes,
        )
        centroid, medoid_id = recompute_centroid_and_medoid(
            [t["ticket_id"] for t in members],
            self.abtt_vec_map,
        )
        self.incident_centroids[inc["incident_id"]] = centroid
        inc["medoid_ticket_id"] = medoid_id
        inc["citizens_affected"] = len(members)
        inc["unsolved_count"] = unsolved_cnt
        inc["status"] = "Open" if unsolved_cnt > 0 else "Resolved"
        inc["language_breakdown"] = dict(langs.most_common())
        inc["max_duration_days"] = max_dur
        inc["total_upvotes"] = total_upvotes
        inc["priority_score"] = score
        inc["priority_level"] = level
        inc["priority_breakdown"] = breakdown
        dates = sorted(members, key=lambda t: parse_timestamp(t["created_at"]))
        inc["created_at"] = dates[0]["created_at"]
        inc["last_reported_at"] = dates[-1]["created_at"]

    def _process_single_embedded_ticket(
        self,
        raw_text: str,
        raw_vec: np.ndarray,
        abtt_vec: np.ndarray,
        ward: str,
        locality: str = "",
        ticket_id: str | None = None,
        created_at: str | None = None,
        language_hint: str | None = None,
        upvotes: int = 0,
        source: str = "live_ui",
        category_reported: str | None = None,
        original_status: str | None = None,
        expected_category: str | None = None,
        enforce_time_window: bool = True,
    ) -> dict[str, Any]:
        tid = ticket_id or self._next_ticket_id()
        ts = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        region = canonical_region(locality)
        eff_status = original_status or "Open"
        is_unsolved = eff_status in UNSOLVED_STATUSES

        meta = parse_complaint_metadata(raw_text, hint_code=language_hint)
        # Routing & OOD abstention strictly use raw Param 2 vectors
        routing = self.router.route_vector(raw_vec)

        # 6-gate deduplication operates in ABTT-1 isotropy-corrected space
        matched_inc, dup_sim = find_duplicate_incident(
            ticket_vec=abtt_vec,
            ward=ward,
            category=routing["category"],
            subcategory=routing["subcategory"],
            locality=region,
            created_at=ts,
            incidents=self.incidents,
            incident_centroids=self.incident_centroids,
            tau_dup=self.tau_dup,
            time_window_days=self.time_window_days,
            enforce_time_window=enforce_time_window,
            enforce_subcategory=True,
            enforce_locality=True,
            allow_resolved=True,
        )

        is_duplicate = matched_inc is not None
        if is_duplicate:
            assert matched_inc is not None
            inc_id = matched_inc["incident_id"]
            old_count = len(matched_inc["linked_ticket_ids"])
            matched_inc["linked_ticket_ids"].append(tid)
            self.incident_centroids[inc_id] = update_running_centroid(
                self.incident_centroids[inc_id],
                old_count,
                abtt_vec,
            )
            action = "linked_duplicate"
        else:
            inc_id = self._next_incident_id()
            matched_inc = {
                "incident_id": inc_id,
                "ward": ward,
                "locality": locality,
                "region": region,
                "category": routing["category"],
                "subcategory": routing["subcategory"],
                "department": routing["department"],
                "medoid_ticket_id": tid,
                "linked_ticket_ids": [tid],
                "citizens_affected": 1,
                "unsolved_count": 1 if is_unsolved else 0,
                "language_breakdown": {meta.detected_language: 1},
                "max_duration_days": meta.duration_days,
                "total_upvotes": upvotes,
                "priority_score": 0,
                "priority_level": "Low",
                "priority_breakdown": {},
                "operator_verified": False,
                "status": "Open" if is_unsolved else "Resolved",
                "created_at": ts,
                "last_reported_at": ts,
            }
            self.incidents.append(matched_inc)
            self.incident_centroids[inc_id] = abtt_vec.astype(np.float32)
            action = "new_incident"

        record = {
            "ticket_id": tid,
            "raw_text": raw_text,
            "detected_script": meta.detected_script,
            "detected_language": meta.detected_language,
            "language_code": meta.language_code,
            "ward": ward,
            "locality": locality,
            "region": region,
            "category_reported": category_reported,
            "expected_category": expected_category,
            "original_status": eff_status,
            "status": eff_status,
            "is_unsolved": is_unsolved,
            "category": routing["category"],
            "subcategory": routing["subcategory"],
            "department": routing["department"],
            "routing_confidence": routing["routing_confidence"],
            "routing_margin": routing["routing_margin"],
            "multi_department_flag": routing["multi_department_flag"],
            "secondary_department": routing.get("secondary_department"),
            "abstained": routing["abstained"],
            "top_matches": routing["top_matches"],
            "extracted_duration_days": meta.duration_days,
            "duration_match": meta.duration_match,
            "incident_id": inc_id,
            "is_duplicate_link": is_duplicate,
            "duplicate_similarity": dup_sim,
            "upvotes": int(upvotes),
            "source": source,
            "created_at": ts,
        }

        self.tickets.append(record)
        self.ticket_by_id[tid] = record
        self.ticket_vec_map[tid] = raw_vec.astype(np.float32)
        self.abtt_vec_map[tid] = abtt_vec.astype(np.float32)
        self._refresh_incident_metrics(matched_inc)

        return {
            "ticket": record,
            "incident": matched_inc,
            "action": action,
            "duplicate_similarity": dup_sim,
        }

    def ingest_ticket(
        self,
        raw_text: str,
        ward: str,
        locality: str = "",
        upvotes: int = 0,
        enforce_time_window: bool = False,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Embed and process a single live citizen complaint."""
        if not self.router.centroids:
            self.router.build_centroids(self.embedder)

        raw_vec = self.embedder.embed_one(raw_text, operation="ingest_live_ticket")
        abtt_vec = self.abtt.transform(raw_vec)
        result = self._process_single_embedded_ticket(
            raw_text=raw_text,
            raw_vec=raw_vec,
            abtt_vec=abtt_vec,
            ward=ward,
            locality=locality,
            upvotes=upvotes,
            source="live_ui",
            original_status="Open",
            enforce_time_window=enforce_time_window,
        )
        if persist:
            self.save_state()
        return result

    def bootstrap_from_seed(self, seed_path: str | Path = "data/seed_tickets.json") -> dict[str, Any]:
        """Reset state, embed taxonomy + seed tickets, fit ABTT-1 projector, and cluster."""
        seed_records = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        seed_records.sort(key=lambda r: parse_timestamp(r["created_at"]))

        self.tickets = []
        self.incidents = []
        self.ticket_by_id = {}
        self.ticket_vec_map = {}
        self.abtt_vec_map = {}
        self.incident_centroids = {}

        self.router.build_centroids(self.embedder)
        texts = [r["raw_text"] for r in seed_records]
        raw_vecs = self.embedder.embed_texts(texts, operation="bootstrap_seed_tickets")

        # Fit ABTT-1 once on the corpus to strip anisotropy & helpline-format nuisance PC1
        self.abtt.fit(raw_vecs)
        abtt_vecs = self.abtt.transform(raw_vecs)

        for rec, raw_vec, abtt_vec in zip(seed_records, raw_vecs, abtt_vecs):
            self._process_single_embedded_ticket(
                raw_text=rec["raw_text"],
                raw_vec=raw_vec,
                abtt_vec=abtt_vec,
                ward=rec["ward"],
                locality=rec.get("locality", ""),
                ticket_id=rec["ticket_id"],
                created_at=rec["created_at"],
                language_hint=rec.get("language"),
                upvotes=int(rec.get("upvotes", 0)),
                source=rec.get("source", "seed"),
                category_reported=rec.get("category_reported"),
                original_status=rec.get("status", "Open"),
                expected_category=rec.get("expected_category"),
                enforce_time_window=True,
            )

        self.save_state()
        return self.get_kpis()

    def confirm_incident(self, incident_id: str) -> bool:
        for inc in self.incidents:
            if inc["incident_id"] == incident_id:
                inc["operator_verified"] = True
                self.save_state()
                return True
        return False

    def mark_incident_resolved(self, incident_id: str) -> bool:
        for inc in self.incidents:
            if inc["incident_id"] == incident_id:
                for tid in inc["linked_ticket_ids"]:
                    t = self.ticket_by_id.get(tid)
                    if t:
                        t["status"] = "Resolved"
                        t["is_unsolved"] = False
                self._refresh_incident_metrics(inc)
                self.save_state()
                return True
        return False

    def split_ticket_from_incident(self, ticket_id: str) -> dict[str, Any] | None:
        ticket = self.ticket_by_id.get(ticket_id)
        if not ticket:
            return None
        old_inc = next((i for i in self.incidents if i["incident_id"] == ticket["incident_id"]), None)
        if not old_inc or len(old_inc["linked_ticket_ids"]) <= 1:
            return None

        old_inc["linked_ticket_ids"].remove(ticket_id)
        self._refresh_incident_metrics(old_inc)

        new_inc_id = self._next_incident_id()
        is_unsolved = ticket.get("is_unsolved", True)
        new_inc = {
            "incident_id": new_inc_id,
            "ward": ticket["ward"],
            "locality": ticket.get("locality", ""),
            "region": ticket.get("region") or canonical_region(ticket.get("locality")),
            "category": ticket["category"],
            "subcategory": ticket["subcategory"],
            "department": ticket["department"],
            "medoid_ticket_id": ticket_id,
            "linked_ticket_ids": [ticket_id],
            "citizens_affected": 1,
            "unsolved_count": 1 if is_unsolved else 0,
            "language_breakdown": {ticket["detected_language"]: 1},
            "max_duration_days": ticket["extracted_duration_days"],
            "total_upvotes": ticket.get("upvotes", 0),
            "priority_score": 0,
            "priority_level": "Low",
            "priority_breakdown": {},
            "operator_verified": True,
            "status": "Open" if is_unsolved else "Resolved",
            "created_at": ticket["created_at"],
            "last_reported_at": ticket["created_at"],
        }
        ticket["incident_id"] = new_inc_id
        ticket["is_duplicate_link"] = False
        ticket["duplicate_similarity"] = 0.0
        self.incidents.append(new_inc)
        self._refresh_incident_metrics(new_inc)
        self.save_state()
        return new_inc

    def semantic_search(
        self,
        query: str,
        top_k: int = 10,
        ward: str | None = None,
        region: str | None = None,
        category: str | None = None,
        unsolved_only: bool = False,
        min_score: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Cross-lingual semantic search in ABTT-1 isotropy-corrected space."""
        if not self.tickets:
            return []

        raw_q = self.embedder.embed_one(query, operation="semantic_search")
        q_abtt = self.abtt.transform(raw_q)

        candidates = [
            t for t in self.tickets
            if (not ward or ward == "All" or t["ward"] == ward)
            and (not region or region == "All" or t.get("region") == region)
            and (not category or category == "All" or t["category"] == category)
            and (not unsolved_only or t.get("is_unsolved", True))
        ]
        if not candidates:
            return []

        mat = np.vstack([self.abtt_vec_map[t["ticket_id"]] for t in candidates]).astype(np.float32)
        scores = mat @ q_abtt
        order = np.argsort(scores)[::-1]

        results = []
        for idx in order[:top_k]:
            sc = float(scores[int(idx)])
            if sc < min_score:
                continue
            item = dict(candidates[int(idx)])
            item["search_score"] = round(sc, 4)
            results.append(item)
        return results

    def get_hotspots(
        self,
        distance_threshold: float = 0.55,
        min_incidents: int = 2,
        unsolved_only: bool = True,
    ) -> list[dict[str, Any]]:
        target = (
            self.incidents
            if unsolved_only
            else [dict(inc, status="Open") for inc in self.incidents]
        )
        return discover_hotspots(
            target,
            self.incident_centroids,
            distance_threshold=distance_threshold,
            min_incidents=min_incidents,
        )

    def get_kpis(self) -> dict[str, Any]:
        raw_count = len(self.tickets)
        inc_count = len(self.incidents)
        dup_links = sum(1 for t in self.tickets if t.get("is_duplicate_link"))
        noise_reduced_pct = round((dup_links / raw_count) * 100.0, 1) if raw_count else 0.0
        unsolved_tickets = sum(1 for t in self.tickets if t.get("is_unsolved", True))
        unsolved_incidents = sum(1 for i in self.incidents if i.get("unsolved_count", 0) > 0)
        critical_unsolved = sum(
            1
            for i in self.incidents
            if i.get("unsolved_count", 0) > 0 and i.get("priority_level") == "Critical"
        )
        critical_all = sum(1 for i in self.incidents if i.get("priority_level") == "Critical")
        multi_dept = sum(1 for t in self.tickets if t.get("multi_department_flag"))
        abstained = sum(1 for t in self.tickets if t.get("abstained"))
        dept_counts = Counter(t["category"] for t in self.tickets)
        lang_counts = Counter(t["detected_language"] for t in self.tickets)

        return {
            "total_raw_tickets": raw_count,
            "unique_incidents": inc_count,
            "duplicate_links": dup_links,
            "noise_reduced_pct": noise_reduced_pct,
            "unsolved_tickets": unsolved_tickets,
            "unsolved_incidents": unsolved_incidents,
            "critical_incidents": critical_all,
            "critical_unsolved_incidents": critical_unsolved,
            "multi_dept_flagged": multi_dept,
            "abstained_manual_triage": abstained,
            "by_category": dict(dept_counts.most_common()),
            "by_language": dict(lang_counts.most_common()),
        }