import os
import sys
import json
import random
from collections import defaultdict

# Import your Phase 2 QA generator directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generate_qa import generate_qa_for_sequence


def recompute_metrics(seq_id: str, counts: list) -> dict:
    """Rebuilds sequence metrics from a (possibly permuted) density curve."""
    start_count = counts[0]
    end_count = counts[-1]
    peak_count = max(counts)
    peak_frame = counts.index(peak_count) + 1

    if end_count > start_count:
        trend = "grew"
    elif end_count < start_count:
        trend = "shrank"
    else:
        trend = "remained stable"

    return {
        "sequence_id": seq_id,
        "num_frames": len(counts),
        "start_count": start_count,
        "end_count": end_count,
        "net_change": end_count - start_count,
        "peak_count": peak_count,
        "peak_frame": peak_frame,
        "avg_count": round(sum(counts) / len(counts), 2),
        "trend": trend,
        "density_curve": counts,
    }


def extract_sequences(metadata: dict) -> list:
    """Normalizes crowd_metadata.json into a flat list of (split, seq_dict)."""
    records = []
    for split, items in metadata.items():
        if isinstance(items, list):
            for seq in items:
                records.append((split, seq))
        elif isinstance(items, dict):
            for seq_id, seq in items.items():
                if "sequence_id" not in seq:
                    seq = {"sequence_id": seq_id, **seq}
                records.append((split, seq))
    return records


def run_shuffle_control(metadata_path: str, num_seeds: int = 10) -> dict:
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    records = extract_sequences(metadata)
    modes = ["ordered", "reversed", "shuffled"]

    # Track overall and per-split stats: stats[scope][mode][category]
    stats = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    )

    for split, seq in records:
        seq_id = seq["sequence_id"]
        orig_curve = seq["density_curve"]

        # Ground-truth answers from the native ordered sequence
        gt_qas = generate_qa_for_sequence(split, recompute_metrics(seq_id, orig_curve))
        gt_by_cat = {q["category"]: q["answer"] for q in gt_qas}

        # 1. Ordered (sanity check)
        for cat, ans in gt_by_cat.items():
            for scope in ("all", split):
                stats[scope]["ordered"][cat]["total"] += 1
                stats[scope]["ordered"][cat]["correct"] += 1

        # 2. Reversed timeline
        rev_curve = list(reversed(orig_curve))
        rev_qas = generate_qa_for_sequence(split, recompute_metrics(seq_id, rev_curve))
        for q in rev_qas:
            cat = q["category"]
            is_match = int(q["answer"] == gt_by_cat[cat])
            for scope in ("all", split):
                stats[scope]["reversed"][cat]["total"] += 1
                stats[scope]["reversed"][cat]["correct"] += is_match

        # 3. Randomly shuffled timelines (averaged over num_seeds)
        for seed in range(num_seeds):
            rng = random.Random(42 + seed)
            shuf_curve = orig_curve.copy()
            rng.shuffle(shuf_curve)
            shuf_qas = generate_qa_for_sequence(split, recompute_metrics(seq_id, shuf_curve))
            for q in shuf_qas:
                cat = q["category"]
                is_match = int(q["answer"] == gt_by_cat[cat])
                for scope in ("all", split):
                    stats[scope]["shuffled"][cat]["total"] += 1
                    stats[scope]["shuffled"][cat]["correct"] += is_match

    # Summarize percentages
    summary = {}
    for scope, mode_dict in stats.items():
        summary[scope] = {}
        for mode in modes:
            summary[scope][mode] = {}
            for cat, vals in mode_dict[mode].items():
                acc = (vals["correct"] / vals["total"] * 100) if vals["total"] else 0.0
                summary[scope][mode][cat] = {
                    "correct": vals["correct"],
                    "total": vals["total"],
                    "accuracy_pct": round(acc, 2),
                }

    return {
        "dataset": "DroneCrowd",
        "num_sequences": len(records),
        "shuffle_seeds": num_seeds,
        "results": summary,
    }


if __name__ == "__main__":
    metadata_path = "data/processed/crowd_metadata.json"
    output_path = "data/processed/shuffle_control_results.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results = run_shuffle_control(metadata_path, num_seeds=10)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nPhase 3A Complete! Evaluated {results['num_sequences']} DroneCrowd sequences (10 shuffle seeds).")
    print("\n--- Overall Accuracy: Ordered vs. Shuffled vs. Reversed ---")
    all_res = results["results"]["all"]
    categories = list(all_res["ordered"].keys())
    print(f"{'Category':24s} | {'Ordered':>8s} | {'Shuffled':>8s} | {'Reversed':>8s} | {'Drop (Ord->Shuf)':>16s}")
    print("-" * 76)
    for cat in categories:
        ord_acc = all_res["ordered"][cat]["accuracy_pct"]
        shuf_acc = all_res["shuffled"][cat]["accuracy_pct"]
        rev_acc = all_res["reversed"][cat]["accuracy_pct"]
        drop = ord_acc - shuf_acc
        print(f"{cat:24s} | {ord_acc:7.2f}% | {shuf_acc:7.2f}% | {rev_acc:7.2f}% | {-drop:+15.2f}%")

    print(f"\nSaved to: {output_path}")