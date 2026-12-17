from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import NagarSetuEngine
from engine.geometry import anisotropy_stats

OOD_QUERIES = [
    "Who won yesterday's IPL cricket match in Mumbai?",
    "Can you suggest a good vada pav recipe using boiled potatoes?",
    "What is the best laptop under 60000 rupees for college coding?",
    "India vs Australia ODI match scorecard and Virat Kohli century",
    "Train ticket refund status for IRCTC PNR 4829103847",
    "Please recommend a romantic Marathi movie to watch this weekend",
    "My mobile phone screen cracked after dropping it on the floor",
    "How to prepare for GATE CSE data structures and algorithms?",
    "Current gold price per 10 grams in Mumbai today",
    "Forgot my Gmail password and recovery phone number is inactive",
]

BMC_TO_UNIFIED = {
    "Pothole": "Roads & Footpaths",
    "Road cave-in": "Roads & Footpaths",
    "Broken paver blocks": "Roads & Footpaths",
    "Waterlogging": "Drainage & Sewerage",
    "Open or broken manhole": "Drainage & Sewerage",
    "Choked drain / nullah overflow": "Drainage & Sewerage",
}


def stats(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float32)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(arr.max()), 4),
    }


def benchmark_space(
    space_name: str,
    vec_map: dict[str, np.ndarray],
    curated: list[dict],
    tau_grid: np.ndarray,
) -> dict:
    pos_sims: list[float] = []
    hard_neg_sims: list[float] = []
    pair_records: list[tuple[float, int]] = []

    for a, b in combinations(curated, 2):
        sim = float(np.dot(vec_map[a["ticket_id"]], vec_map[b["ticket_id"]]))
        same_ward = a["ward"] == b["ward"]
        same_cat = a["expected_category"] == b["expected_category"]
        same_sub = a["category_reported"] == b["category_reported"]
        if same_ward and same_cat and same_sub:
            pos_sims.append(sim)
            pair_records.append((sim, 1))
        elif same_cat and not same_sub:
            hard_neg_sims.append(sim)
            pair_records.append((sim, 0))

    y_true = [y for _, y in pair_records]
    y_score = [s for s, _ in pair_records]
    auc = round(float(roc_auc_score(y_true, y_score)), 4)
    ap = round(float(average_precision_score(y_true, y_score)), 4)

    sweep = []
    for tau in tau_grid:
        tau_f = round(float(tau), 2)
        tp = sum(1 for s, y in pair_records if s >= tau_f and y == 1)
        fp = sum(1 for s, y in pair_records if s >= tau_f and y == 0)
        fn = sum(1 for s, y in pair_records if s < tau_f and y == 1)
        tn = sum(1 for s, y in pair_records if s < tau_f and y == 0)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        sweep.append(
            {
                "tau": tau_f,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

    best_f1 = max(sweep, key=lambda r: (r["f1"], r["precision"]))
    p100 = [r for r in sweep if r["fp"] == 0 and r["recall"] > 0]
    prec_first = max(p100, key=lambda r: r["recall"]) if p100 else best_f1

    # Cross-lingual retrieval (non-English query -> retrieve same issue in another language)
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for t in curated:
        groups[(t["ward"], t["expected_category"], t["category_reported"])].append(t)

    eval_queries = []
    for _, items in groups.items():
        if len(items) < 2 or len({it["detected_language"] for it in items}) < 2:
            continue
        for q_item in items:
            if q_item["detected_language"] != "English":
                targets = {
                    x["ticket_id"]
                    for x in items
                    if x["ticket_id"] != q_item["ticket_id"] and x["detected_language"] != q_item["detected_language"]
                }
                if targets:
                    eval_queries.append((q_item, targets))

    cur_ids = [t["ticket_id"] for t in curated]
    cur_mat = np.vstack([vec_map[tid] for tid in cur_ids]).astype(np.float32)
    r1_hits, r3_hits, rr_sum = 0, 0, 0.0
    for q_item, targets in eval_queries:
        sims = cur_mat @ vec_map[q_item["ticket_id"]]
        ranked = [cur_ids[int(i)] for i in np.argsort(sims)[::-1] if cur_ids[int(i)] != q_item["ticket_id"]]
        rank = next((idx + 1 for idx, tid in enumerate(ranked) if tid in targets), None)
        if rank == 1:
            r1_hits += 1
        if rank is not None and rank <= 3:
            r3_hits += 1
        if rank is not None:
            rr_sum += 1.0 / rank

    nq = len(eval_queries)
    xl = {
        "queries": nq,
        "recall_at_1": round(r1_hits / nq, 4) if nq else 0.0,
        "recall_at_3": round(r3_hits / nq, 4) if nq else 0.0,
        "mrr": round(rr_sum / nq, 4) if nq else 0.0,
    }

    # Unsupervised 12-subcategory clustering quality on curated 60 (average cosine linkage)
    true_subs = [t["category_reported"] for t in curated]
    pred_lbls = AgglomerativeClustering(n_clusters=12, metric="cosine", linkage="average").fit_predict(cur_mat)
    ari = round(float(adjusted_rand_score(true_subs, pred_lbls)), 4)
    nmi = round(float(normalized_mutual_info_score(true_subs, pred_lbls)), 4)

    return {
        "space": space_name,
        "roc_auc": auc,
        "pr_auc": ap,
        "best_f1": best_f1,
        "precision_100": prec_first,
        "cross_lingual": xl,
        "curated_12sub_ari": ari,
        "curated_12sub_nmi": nmi,
        "pos_stats": stats(pos_sims),
        "hard_neg_stats": stats(hard_neg_sims),
        "sweep": sweep,
    }


def main() -> None:
    engine = NagarSetuEngine(taxonomy_path="data/taxonomy.json", state_dir="data/state")
    if not engine.tickets:
        raise RuntimeError("No cached state found. Run python scripts/bootstrap.py first.")

    engine.router._ensure_ready()

    raw_mat = np.vstack([engine.ticket_vec_map[t["ticket_id"]] for t in engine.tickets]).astype(np.float32)
    abtt_mat = np.vstack([engine.abtt_vec_map[t["ticket_id"]] for t in engine.tickets]).astype(np.float32)
    aniso = {
        "raw": anisotropy_stats(raw_mat),
        "abtt1": anisotropy_stats(abtt_mat),
    }

    # 1. Cluster integrity audit
    sorted_incs = sorted(engine.incidents, key=lambda x: x["citizens_affected"], reverse=True)
    snowball_audit = []
    for inc in sorted_incs[:5]:
        members = [engine.ticket_by_id[tid] for tid in inc["linked_ticket_ids"] if tid in engine.ticket_by_id]
        regs = Counter(m.get("region", "Unspecified") for m in members)
        snowball_audit.append(
            {
                "incident_id": inc["incident_id"],
                "ward": inc["ward"],
                "region": inc.get("region", "Unspecified"),
                "category": inc["category"],
                "subcategory": inc["subcategory"],
                "reports": len(members),
                "unsolved_count": inc.get("unsolved_count", 0),
                "unique_regions": len(regs),
                "regions": dict(regs.most_common()),
                "languages": inc["language_breakdown"],
            }
        )

    # 2. Curated 6-department routing evaluation (Raw space)
    curated = [t for t in engine.tickets if t.get("source") == "curated_seed" and t.get("expected_category")]
    y_true = [t["expected_category"] for t in curated]
    y_pred = [t["category"] for t in curated]
    correct = sum(a == b for a, b in zip(y_true, y_pred))
    routing_acc = round(correct / len(curated), 4) if curated else 0.0
    labels = sorted(set(y_true))
    macro_f1 = round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4)

    # 3. Side-by-side Raw vs. ABTT-1 benchmark
    raw_bench = benchmark_space("Raw Param 2 Cosine", engine.ticket_vec_map, curated, np.arange(0.50, 0.97, 0.02))
    abtt_bench = benchmark_space("ABTT-1 (Centered − PC1)", engine.abtt_vec_map, curated, np.arange(0.10, 0.87, 0.02))

    space_comparison = [
        {
            "Space": b["space"],
            "Dedup ROC-AUC": b["roc_auc"],
            "Dedup PR-AUC": b["pr_auc"],
            "Best F1": b["best_f1"]["f1"],
            "Best τ": b["best_f1"]["tau"],
            "Recall @ 100% Prec": b["precision_100"]["recall"],
            "τ @ 100% Prec": b["precision_100"]["tau"],
            "Cross-Lingual R@1": b["cross_lingual"]["recall_at_1"],
            "Cross-Lingual MRR": b["cross_lingual"]["mrr"],
            "12-Subcat Cluster ARI": b["curated_12sub_ari"],
            "12-Subcat Cluster NMI": b["curated_12sub_nmi"],
        }
        for b in (raw_bench, abtt_bench)
    ]

    # 4. Out-of-domain abstention check (cached after first run)
    ood_vecs = engine.embedder.embed_texts(OOD_QUERIES, operation="eval_ood_abstention")
    assert engine.router._matrix is not None
    ood_scores = [round(float((engine.router._matrix @ v).max()), 4) for v in ood_vecs]
    in_domain_confs = [float(t["routing_confidence"]) for t in engine.tickets]
    in_domain_margins = [float(t["routing_margin"]) for t in engine.tickets]
    ood_max = max(ood_scores)
    ood_rejected = sum(1 for s in ood_scores if s < engine.router.tau_min)

    # 5. BMC dropdown vs. NagarSetu semantic disagreements
    bmc = [t for t in engine.tickets if t.get("source") == "bmc_csv"]
    bmc_disagree = []
    for t in bmc:
        rep = t.get("category_reported", "")
        mapped_rep = BMC_TO_UNIFIED.get(rep)
        if mapped_rep and mapped_rep != t["category"]:
            bmc_disagree.append(
                {
                    "ticket_id": t["ticket_id"],
                    "ward": t["ward"],
                    "region": t.get("region", "Unspecified"),
                    "reported_dropdown": rep,
                    "predicted_category": t["category"],
                    "predicted_subcategory": t["subcategory"],
                    "confidence": t["routing_confidence"],
                    "text": t["raw_text"],
                }
            )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_dim": int(raw_mat.shape[1]),
        "current_config": {
            "tau_min": engine.router.tau_min,
            "tau_margin": engine.router.tau_margin,
            "tau_dup_abtt1": engine.tau_dup,
            "time_window_days": engine.time_window_days,
        },
        "anisotropy": aniso,
        "space_comparison": space_comparison,
        "snowball_audit": snowball_audit,
        "routing_curated": {
            "total": len(curated),
            "correct": correct,
            "accuracy": routing_acc,
            "macro_f1": macro_f1,
            "in_domain_conf_stats": stats(in_domain_confs),
            "in_domain_margin_stats": stats(in_domain_margins),
        },
        "routing_ood": {
            "total": len(OOD_QUERIES),
            "rejected_at_tau_min": ood_rejected,
            "max_score": ood_max,
            "stats": stats(ood_scores),
            "samples": [{"query": q, "max_centroid_sim": s} for q, s in zip(OOD_QUERIES, ood_scores)],
            "recommended_tau_min": 0.65,
        },
        "similarity_stats": {
            "abtt1_true_cross_lingual_dup": abtt_bench["pos_stats"],
            "abtt1_hard_neg_same_cat_diff_sub": abtt_bench["hard_neg_stats"],
            "raw_true_cross_lingual_dup": raw_bench["pos_stats"],
            "raw_hard_neg_same_cat_diff_sub": raw_bench["hard_neg_stats"],
        },
        "dedup_sweep": abtt_bench["sweep"],
        "best_dedup_f1": abtt_bench["best_f1"],
        "precision_first_dedup": abtt_bench["precision_100"],
        "cross_lingual_retrieval": abtt_bench["cross_lingual"],
        "bmc_dropdown_disagreements_count": len(bmc_disagree),
        "bmc_dropdown_disagreements_sample": bmc_disagree[:10],
    }

    out_path = Path("data/state/eval_report.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== EVALUATION SUMMARY (RAW vs. ABTT-1) ===")
    print(f"Anisotropy (Raw)   : ||mu||={aniso['raw']['mean_vec_norm']} | cone={aniso['raw']['cone_half_angle_deg']}° | mean_cos={aniso['raw']['pairwise_cos_mean']}")
    print(f"Anisotropy (ABTT-1): ||mu||={aniso['abtt1']['mean_vec_norm']} | cone={aniso['abtt1']['cone_half_angle_deg']}° | mean_cos={aniso['abtt1']['pairwise_cos_mean']}")
    print(f"Curated 6-Dept Routing : {correct}/{len(curated)} ({routing_acc*100:.1f}%) | Macro-F1 = {macro_f1:.4f}")
    print(f"OOD Rejection (τ={engine.router.tau_min}): {ood_rejected}/{len(OOD_QUERIES)} rejected | max OOD sim = {ood_max:.4f}")
    print("\n--- Space Comparison ---")
    for row in space_comparison:
        print(
            f"  {row['Space']:25s} | AUC={row['Dedup ROC-AUC']:.4f} AP={row['Dedup PR-AUC']:.4f} | "
            f"BestF1={row['Best F1']:.3f} (τ={row['Best τ']}) | R@P100={row['Recall @ 100% Prec']*100:.1f}% (τ={row['τ @ 100% Prec']}) | "
            f"XL-R@1={row['Cross-Lingual R@1']*100:.1f}% MRR={row['Cross-Lingual MRR']:.3f} | ARI={row['12-Subcat Cluster ARI']:.4f}"
        )
    print(f"\nLargest Incidents After 6-Gate ABTT-1 (max reports = {snowball_audit[0]['reports']}):")
    for s in snowball_audit[:5]:
        print(f"  {s['incident_id']} | Ward {s['ward']} ({s['region']}) | {s['subcategory']} | {s['reports']} reports ({s['unsolved_count']} unsolved)")
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()