import os
import sys
import glob
import json
import math
import random
from collections import defaultdict

import torch
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from lwcc import LWCC

# Import your Phase 2 QA generator directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generate_qa import generate_qa_for_sequence


def recompute_metrics(seq_id: str, counts: list) -> dict:
    """Rebuilds sequence metrics from a density curve."""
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


def load_test_metadata(metadata_path: str) -> dict:
    """Loads DroneCrowd test_data ground-truth density curves indexed by int(seq_id)."""
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    test_items = metadata.get("test_data", metadata.get("test", []))
    by_id = {}
    if isinstance(test_items, list):
        for seq in test_items:
            by_id[int(seq["sequence_id"])] = seq
    elif isinstance(test_items, dict):
        for seq_id, seq in test_items.items():
            by_id[int(seq_id)] = {"sequence_id": seq_id, **seq}
    return by_id


def run_benchmark(
    images_dir: str,
    testlist_path: str,
    metadata_path: str,
    model_name: str = "DM-Count",
    model_weights: str = "QNRF",
    stride: int = 5,
    num_seeds: int = 10,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_name} ({model_weights}) on {device}...")
    model = LWCC.load_model(model_name=model_name, model_weights=model_weights)
    model = model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    gt_by_id = load_test_metadata(metadata_path)
    with open(testlist_path, "r") as f:
        seq_ids = [line.strip() for line in f if line.strip()]

    stats = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    abs_errors = []
    sq_errors = []
    per_sequence_logs = []

    for raw_id in tqdm(seq_ids, desc="Benchmarking test_data"):
        seq_num = int(raw_id)
        if seq_num not in gt_by_id:
            continue

        gt_curve_full = gt_by_id[seq_num]["density_curve"]
        pattern = os.path.join(images_dir, f"img{seq_num:03d}*.jpg")
        frame_paths = sorted(glob.glob(pattern))
        if not frame_paths:
            continue

        # Align lengths and apply temporal stride
        n = min(len(frame_paths), len(gt_curve_full))
        indices = list(range(0, n, stride))
        sampled_paths = [frame_paths[i] for i in indices]
        gt_sampled = [gt_curve_full[i] for i in indices]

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

        # Counting error metrics
        for g, p in zip(gt_sampled, pred_sampled):
            err = abs(p - g)
            abs_errors.append(err)
            sq_errors.append(err ** 2)

        # Ground-truth QA from native ordered GT curve
        gt_qas = generate_qa_for_sequence("test_data", recompute_metrics(raw_id, gt_sampled))
        gt_ans = {q["category"]: q["answer"] for q in gt_qas}

        # 1. Ordered model prediction
        ord_qas = generate_qa_for_sequence("test_data", recompute_metrics(raw_id, pred_sampled))
        for q in ord_qas:
            cat = q["category"]
            stats["ordered"][cat]["total"] += 1
            stats["ordered"][cat]["correct"] += int(q["answer"] == gt_ans[cat])

        # 2. Reversed model prediction
        rev_qas = generate_qa_for_sequence("test_data", recompute_metrics(raw_id, list(reversed(pred_sampled))))
        for q in rev_qas:
            cat = q["category"]
            stats["reversed"][cat]["total"] += 1
            stats["reversed"][cat]["correct"] += int(q["answer"] == gt_ans[cat])

        # 3. Shuffled model prediction (10-seed Monte Carlo)
        for seed in range(num_seeds):
            rng = random.Random(42 + seed)
            shuf_pred = pred_sampled.copy()
            rng.shuffle(shuf_pred)
            shuf_qas = generate_qa_for_sequence("test_data", recompute_metrics(raw_id, shuf_pred))
            for q in shuf_qas:
                cat = q["category"]
                stats["shuffled"][cat]["total"] += 1
                stats["shuffled"][cat]["correct"] += int(q["answer"] == gt_ans[cat])

        seq_mae = sum(abs(p - g) for g, p in zip(gt_sampled, pred_sampled)) / len(gt_sampled)
        per_sequence_logs.append({
            "sequence_id": raw_id,
            "frames_evaluated": len(sampled_paths),
            "mae": round(seq_mae, 2),
            "gt_curve_sampled": gt_sampled,
            "pred_curve_sampled": pred_sampled,
        })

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
        "dataset": "DroneCrowd (test_data)",
        "model": f"{model_name} ({model_weights})",
        "frame_stride": stride,
        "num_sequences": len(per_sequence_logs),
        "counting_metrics": {
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
        },
        "qa_accuracy": qa_summary,
        "sequences": per_sequence_logs,
    }


if __name__ == "__main__":
    output_path = "data/processed/phase3_benchmark_results.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results = run_benchmark(
        images_dir="/mnt/d/Dataset/DroneCrowd/test_data/images",
        testlist_path="/mnt/d/Dataset/DroneCrowd/testlist.txt",
        metadata_path="data/processed/crowd_metadata.json",
        model_name="DM-Count",
        model_weights="QNRF",
        stride=5,
        num_seeds=10,
    )

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nPhase 3B Complete! Evaluated {results['num_sequences']} test_data sequences (stride={results['frame_stride']}).")
    print(f"Counting Metrics -> MAE: {results['counting_metrics']['MAE']} | RMSE: {results['counting_metrics']['RMSE']}")
    print("\n--- Baseline Model QA Accuracy: Ordered vs. Shuffled vs. Reversed ---")
    qa = results["qa_accuracy"]
    categories = list(qa["ordered"].keys())
    print(f"{'Category':24s} | {'Ordered':>8s} | {'Shuffled':>8s} | {'Reversed':>8s} | {'Drop (Ord->Shuf)':>16s}")
    print("-" * 76)
    for cat in categories:
        ord_acc = qa["ordered"][cat]["accuracy_pct"]
        shuf_acc = qa["shuffled"][cat]["accuracy_pct"]
        rev_acc = qa["reversed"][cat]["accuracy_pct"]
        drop = ord_acc - shuf_acc
        print(f"{cat:24s} | {ord_acc:7.2f}% | {shuf_acc:7.2f}% | {rev_acc:7.2f}% | {-drop:+15.2f}%")

    print(f"\nSaved to: {output_path}")