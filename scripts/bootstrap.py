import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import NagarSetuEngine


def main() -> None:
    engine = NagarSetuEngine(
        taxonomy_path="data/taxonomy.json",
        state_dir="data/state",
        tau_min=0.65,
        tau_margin=0.02,
        tau_dup=0.47,
        time_window_days=7,
    )

    print("1/2 Testing Param 2 Embedding API / cache connection...")
    test_vec = engine.embedder.embed_one(
        "No water supply in Parel for three days",
        operation="smoke_test",
    )
    print(f"    OK — vector shape={test_vec.shape}, L2 norm={float((test_vec**2).sum()**0.5):.4f}")

    print("2/2 Bootstrapping taxonomy centroids + ABTT-1 projector + 460 seed tickets...")
    kpis = engine.bootstrap_from_seed("data/seed_tickets.json")
    print("\n=== BOOTSTRAP KPIs (ABTT-1 + 6-GATE) ===")
    print(json.dumps(kpis, ensure_ascii=False, indent=2))

    multi_lang = [
        i for i in engine.incidents
        if i["citizens_affected"] >= 2 and len(i["language_breakdown"]) >= 2
    ]
    multi_lang.sort(key=lambda x: (x["unsolved_count"] > 0, x["citizens_affected"]), reverse=True)
    print(f"\nDiscovered {len(multi_lang)} clean cross-lingual incident clusters (max size={max(i['citizens_affected'] for i in engine.incidents)}):")
    for inc in multi_lang[:6]:
        print(
            f"  - {inc['incident_id']} | Ward {inc['ward']} ({inc['region']}) | "
            f"{inc['category']} / {inc['subcategory']} | {inc['citizens_affected']} reports "
            f"({inc['unsolved_count']} unsolved) | langs={inc['language_breakdown']}"
        )

    print("\nState + ABTT-1 parameters saved to data/state/.")


if __name__ == "__main__":
    main()