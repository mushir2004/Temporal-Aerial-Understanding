import os
import sys
import glob
import json
import math
import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from lwcc import LWCC

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generate_qa import generate_qa_for_sequence


def recompute_metrics(seq_id: str, counts: list) -> dict:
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


def smooth_curve(counts: list, window: int = 5) -> list:
    """Centered moving average with edge padding to preserve curve length."""
    arr = np.array(counts, dtype=float)
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    return [max(0, int(round(x))) for x in smoothed]


def evaluate_curves(sequences: list, num_seeds: int = 10) -> dict:
    """Evaluates MAE, RMSE, and Ordered/Shuffled/Reversed QA accuracy for a set of curves."""
    stats = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    abs_errors, sq_errors = [], []

    for item in sequences:
        seq_id = item["sequence_id"]
        gt_curve = item["gt_curve_sampled"]
        pred_curve = item["pred_curve_sampled"]

        for g, p in zip(gt_curve, pred_curve):
            err = abs(p - g)
            abs_errors.append(err)
            sq_errors.append(err ** 2)

        gt_qas = generate_qa_for_sequence("test_data", recompute_metrics(seq_id, gt_curve))
        gt_ans = {q["category"]: q["answer"] for q in gt_qas}

        # Ordered
        ord_qas = generate_qa_for_sequence("test_data", recompute_metrics(seq_id, pred_curve))
        for q in ord_qas:
            cat = q["category"]
            stats["ordered"][cat]["total"] += 1
            stats["ordered"][cat]["correct"] += int(q["answer"] == gt_ans[cat])

        # Reversed
        rev_qas = generate_qa_for_sequence("test_data", recompute_metrics(seq_id, list(reversed(pred_curve))))
        for q in rev_qas:
            cat = q["category"]
            stats["reversed"][cat]["total"] += 1
            stats["reversed"][cat]["correct"] += int(q["answer"] == gt_ans[cat])

        # Shuffled (10-seed Monte Carlo)
        for seed in range(num_seeds):
            rng = random.Random(42 + seed)
            shuf_pred = pred_curve.copy()
            rng.shuffle(shuf_pred)
            shuf_qas = generate_qa_for_sequence("test_data", recompute_metrics(seq_id, shuf_pred))
            for q in shuf_qas:
                cat = q["category"]
                stats["shuffled"][cat]["total"] += 1
                stats["shuffled"][cat]["correct"] += int(q["answer"] == gt_ans[cat])

    mae = sum(abs_errors) / len(abs_errors) if abs_errors else 0.0
    rmse = math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0

    qa_summary = {}
    for mode in ("ordered", "shuffled", "reversed"):
        qa_summary[mode] = {}
        for cat, vals in stats[mode].items():
            acc = (vals["correct"] / vals["total"] * 100) if vals["total"] else 0.0
            qa_summary[mode][cat] = {
                "correct": vals["correct"],
                "total": vals["total"],
                "accuracy_pct": round(acc, 2),
            }

    return {
        "counting_metrics": {"MAE": round(mae, 2), "RMSE": round(rmse, 2)},
        "qa_accuracy": qa_summary,
    }


def run_csrnet_inference(dm_sequences: list, images_dir: str, stride: int = 5) -> list:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading CSRNet (SHA) on {device}...")
    model = LWCC.load_model(model_name="CSRNet", model_weights="SHA")
    model = model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    csrnet_sequences = []
    for item in tqdm(dm_sequences, desc="Running CSRNet on test_data"):
        raw_id = item["sequence_id"]
        seq_num = int(raw_id)
        gt_sampled = item["gt_curve_sampled"]

        pattern = os.path.join(images_dir, f"img{seq_num:03d}*.jpg")
        frame_paths = sorted(glob.glob(pattern))
        indices = list(range(0, len(frame_paths), stride))[: len(gt_sampled)]
        sampled_paths = [frame_paths[i] for i in indices]

        pred_sampled = []
        with torch.no_grad():
            for fp in sampled_paths:
                img = Image.open(fp).convert("RGB")
                tensor = preprocess(img).unsqueeze(0).to(device)
                out = model(tensor)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                pred_count = max(0, int(round(float(out.sum().item()))))
                pred_sampled.append(pred_count)

        csrnet_sequences.append({
            "sequence_id": raw_id,
            "frames_evaluated": len(sampled_paths),
            "gt_curve_sampled": gt_sampled,
            "pred_curve_sampled": pred_sampled,
        })

    return csrnet_sequences


if __name__ == "__main__":
    dm_path = "data/processed/phase3_benchmark_results.json"
    output_path = "data/processed/phase3b_full_comparison.json"

    with open(dm_path, "r") as f:
        dm_data = json.load(f)

    dm_raw_seqs = dm_data["sequences"]
    stride = dm_data.get("frame_stride", 5)

    # 1. Run CSRNet on the exact same test_data frames
    csr_raw_seqs = run_csrnet_inference(
        dm_raw_seqs,
        images_dir="/mnt/d/Dataset/DroneCrowd/test_data/images",
        stride=stride,
    )

    # 2. Apply 5-frame temporal smoothing to both models
    window = 5
    dm_smooth_seqs = [
        {**s, "pred_curve_sampled": smooth_curve(s["pred_curve_sampled"], window=window)}
        for s in dm_raw_seqs
    ]
    csr_smooth_seqs = [
        {**s, "pred_curve_sampled": smooth_curve(s["pred_curve_sampled"], window=window)}
        for s in csr_raw_seqs
    ]

    # 3. Evaluate all 4 configurations
    configs = {
        "DM-Count (Raw)": dm_raw_seqs,
        f"DM-Count (Smoothed w={window})": dm_smooth_seqs,
        "CSRNet (Raw)": csr_raw_seqs,
        f"CSRNet (Smoothed w={window})": csr_smooth_seqs,
    }

    summary = {}
    for name, seqs in configs.items():
        summary[name] = evaluate_curves(seqs, num_seeds=10)

    output = {
        "dataset": "DroneCrowd (test_data)",
        "frame_stride": stride,
        "smoothing_window": window,
        "models": summary,
        "csrnet_sequences": csr_raw_seqs,
        "csrnet_smoothed_sequences": csr_smooth_seqs,
        "dm_count_smoothed_sequences": dm_smooth_seqs,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print("\n--- Phase 3B Complete: 4-Way Comparison (Ordered Accuracy & MAE) ---")
    header = f"{'Model':26s} | {'MAE':>6s} | {'Trend':>7s} | {'Local.':>7s} | {'Compar.':>7s} | {'Static':>7s}"
    print(header)
    print("-" * len(header))
    for name, res in summary.items():
        mae = res["counting_metrics"]["MAE"]
        qa = res["qa_accuracy"]["ordered"]
        print(
            f"{name:26s} | {mae:6.2f} | "
            f"{qa['temporal_trend']['accuracy_pct']:6.2f}% | "
            f"{qa['temporal_localization']['accuracy_pct']:6.2f}% | "
            f"{qa['temporal_comparison']['accuracy_pct']:6.2f}% | "
            f"{qa['static_control_max']['accuracy_pct']:6.2f}%"
        )
    print(f"\nSaved to: {output_path}")