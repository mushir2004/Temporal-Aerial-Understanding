import os
import re
import sys
import json
import zipfile
from collections import defaultdict
from itertools import combinations

# Import your Phase 2 QA generator directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generate_qa import generate_qa_for_sequence


def build_sequence_metrics(seq_id: str, frames: list, counts: list) -> dict:
    """Formats a density curve into the exact schema expected by generate_qa.py."""
    start_count = counts[0]
    end_count = counts[-1]
    peak_count = max(counts)
    peak_idx = counts.index(peak_count)
    peak_frame = frames[peak_idx]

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


def extract_matrix_curves(zip_path: str) -> dict:
    """Streams per-frame visible pedestrian counts directly from MATRIX_30x30.zip."""
    los_pattern = re.compile(r"matchings/Pedestrians/LoS/(Drone\d+)_3d_(\d+)\.txt$")
    global_pattern = re.compile(r"matchings/Pedestrians/3d_(\d+)\.txt$")

    # {view_name: {frame_num: count}}
    raw_counts = defaultdict(dict)

    print(f"Streaming annotations directly from {zip_path} (no unzipping)...")
    with zipfile.ZipFile(zip_path, "r") as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue

            los_match = los_pattern.search(name)
            global_match = global_pattern.search(name)

            if los_match:
                view_name = los_match.group(1)
                frame_num = int(los_match.group(2))
            elif global_match:
                view_name = "Global_3D"
                frame_num = int(global_match.group(1))
            else:
                continue

            content = z.read(name).decode("utf-8", errors="ignore")
            # Count non-empty lines (1 line = 1 visible pedestrian)
            count = sum(1 for line in content.splitlines() if line.strip())
            raw_counts[view_name][frame_num] = count

    return dict(sorted(raw_counts.items()))


def evaluate_cross_view_consistency(raw_counts: dict, window_size: int = 100) -> dict:
    """Slices synchronized streams into clips and computes Cross-View QA Agreement."""
    drones = sorted([k for k in raw_counts.keys() if k.startswith("Drone")])
    all_frames = sorted(raw_counts[drones[0]].keys())

    # Slice into non-overlapping temporal clips (e.g., 10 clips of 100 frames)
    clips = [
        all_frames[i : i + window_size]
        for i in range(0, len(all_frames) - window_size + 1, window_size)
    ]

    category_stats = defaultdict(lambda: {"matches": 0, "total": 0})
    global_vs_drone_stats = defaultdict(lambda: {"matches": 0, "total": 0})
    clip_details = []

    for clip_idx, clip_frames in enumerate(clips):
        clip_id = f"clip_{clip_idx + 1:02d}"
        view_qas = {}

        # Generate Programmatic QA for Global_3D and every Drone view on this clip
        for view in ["Global_3D"] + drones:
            if view not in raw_counts:
                continue
            counts = [raw_counts[view].get(f, 0) for f in clip_frames]
            # Use 1-based relative frame indices inside each clip
            rel_frames = list(range(1, len(counts) + 1))
            seq_metrics = build_sequence_metrics(f"{clip_id}_{view}", rel_frames, counts)
            qa_list = generate_qa_for_sequence("matrix_cross_view", seq_metrics)
            view_qas[view] = {q["category"]: q["answer"] for q in qa_list}

        # 1. Pairwise Drone-to-Drone Agreement (all 28 pairs of 8 drones)
        for d1, d2 in combinations(drones, 2):
            for cat in view_qas[d1]:
                category_stats[cat]["total"] += 1
                if view_qas[d1][cat] == view_qas[d2][cat]:
                    category_stats[cat]["matches"] += 1

        # 2. Each Drone vs. Unoccluded Global 3D Ground Truth
        if "Global_3D" in view_qas:
            for d in drones:
                for cat in view_qas[d]:
                    global_vs_drone_stats[cat]["total"] += 1
                    if view_qas[d][cat] == view_qas["Global_3D"][cat]:
                        global_vs_drone_stats[cat]["matches"] += 1

        clip_details.append({
            "clip_id": clip_id,
            "frame_range": [clip_frames[0], clip_frames[-1]],
            "answers_by_view": view_qas,
        })

    def summarize(stats_dict):
        summary = {}
        for cat, vals in stats_dict.items():
            rate = (vals["matches"] / vals["total"] * 100) if vals["total"] else 0.0
            summary[cat] = {
                "matches": vals["matches"],
                "total_comparisons": vals["total"],
                "agreement_rate_pct": round(rate, 2),
            }
        return summary

    return {
        "dataset": "MATRIX_30x30 (Line-of-Sight Multi-Drone)",
        "num_drones": len(drones),
        "drones": drones,
        "window_size_frames": window_size,
        "num_clips": len(clips),
        "pairwise_drone_agreement": summarize(category_stats),
        "drone_vs_global_3d_agreement": summarize(global_vs_drone_stats),
        "clips": clip_details,
    }


if __name__ == "__main__":
    zip_path = "/mnt/d/Dataset/MATRIX_30x30.zip"
    output_path = "data/processed/cross_view_consistency.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    raw_counts = extract_matrix_curves(zip_path)
    results = evaluate_cross_view_consistency(raw_counts, window_size=100)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nPhase 2.5 Complete! Evaluated {results['num_drones']} synchronized drones across {results['num_clips']} clips.")
    print("\n--- Pairwise Cross-View QA Agreement (Drone i vs. Drone j) ---")
    for cat, stats in results["pairwise_drone_agreement"].items():
        print(f"  - {cat:22s}: {stats['agreement_rate_pct']:6.2f}% ({stats['matches']}/{stats['total_comparisons']})")

    print("\n--- Occluded Drone View vs. Global 3D Ground Truth ---")
    for cat, stats in results["drone_vs_global_3d_agreement"].items():
        print(f"  - {cat:22s}: {stats['agreement_rate_pct']:6.2f}% ({stats['matches']}/{stats['total_comparisons']})")

    print(f"\nSaved to: {output_path}")