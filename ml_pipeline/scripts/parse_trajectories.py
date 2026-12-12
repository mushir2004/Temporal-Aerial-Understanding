import os
import re
import glob
import json
from collections import defaultdict
import scipy.io
import torch


def extract_frame_count(mat_path: str) -> int:
    """Reads a DroneCrowd GT_img*.mat file and returns the head count."""
    data = scipy.io.loadmat(mat_path)
    # Standard DroneCrowd/ShanghaiTech nested structure: image_info[0, 0][0, 0][0] -> (N, 2) locations
    info = data["image_info"][0, 0][0, 0]
    locations = info[0]
    return int(locations.shape[0])


def parse_sequence(seq_id: str, frame_files: list) -> dict:
    """Computes PS4 temporal crowd metrics for a single video sequence."""
    # Sort frames chronologically by frame number
    frame_files.sort(key=lambda x: x[0])

    frames = []
    counts = []
    skipped = 0

    for frame_num, mat_path in frame_files:
        try:
            count = extract_frame_count(mat_path)
            frames.append(frame_num)
            counts.append(count)
        except Exception:
            skipped += 1

    if not counts:
        return None

    density_tensor = torch.tensor(counts, dtype=torch.float32)
    start_count = counts[0]
    end_count = counts[-1]
    peak_count = int(density_tensor.max().item())
    peak_idx = int(density_tensor.argmax().item())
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
        "skipped_frames": skipped,
        "start_count": start_count,
        "end_count": end_count,
        "net_change": end_count - start_count,
        "peak_count": peak_count,
        "peak_frame": peak_frame,
        "min_count": int(density_tensor.min().item()),
        "avg_count": round(float(density_tensor.mean().item()), 2),
        "trend": trend,
        "density_curve": counts,
    }


def group_mat_files_by_sequence(gt_dir: str) -> dict:
    """Groups GT_imgXXXYYY.mat files into {sequence_id: [(frame_num, path), ...]}."""
    mat_files = glob.glob(os.path.join(gt_dir, "GT_img*.mat"))
    sequences = defaultdict(list)

    pattern = re.compile(r"GT_img(\d{3})(\d{3})\.mat$")
    for path in mat_files:
        filename = os.path.basename(path)
        match = pattern.match(filename)
        if match:
            seq_id, frame_num = match.group(1), int(match.group(2))
            sequences[seq_id].append((frame_num, path))

    return dict(sorted(sequences.items()))


if __name__ == "__main__":
    dataset_root = "/mnt/d/Dataset/DroneCrowd"
    output_path = "data/processed/crowd_metadata.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    splits = ["train_data", "val_data", "test_data"]
    all_metadata = {}

    for split in splits:
        gt_dir = os.path.join(dataset_root, split, "ground_truth")
        if not os.path.isdir(gt_dir):
            continue

        sequences = group_mat_files_by_sequence(gt_dir)
        print(f"[{split}] Found {len(sequences)} sequences. Parsing...")

        split_results = []
        for seq_id, frame_files in sequences.items():
            metrics = parse_sequence(seq_id, frame_files)
            if metrics:
                split_results.append(metrics)

        all_metadata[split] = split_results
        print(f"[{split}] Successfully parsed {len(split_results)} sequences.")

    with open(output_path, "w") as f:
        json.dump(all_metadata, f, indent=2)

    print(f"\nPhase 1 Complete! Structured metadata saved to: {output_path}")