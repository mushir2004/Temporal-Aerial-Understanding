import os
import json


def generate_qa_for_sequence(split: str, seq: dict) -> list:
    """Generates temporal and static-control QA pairs for a single DroneCrowd sequence."""
    seq_id = seq["sequence_id"]
    num_frames = seq["num_frames"]
    peak_frame = seq["peak_frame"]
    midpoint = num_frames / 2.0

    peak_half = "first half" if peak_frame <= midpoint else "second half"

    # Calculate first-half vs second-half average density for segment comparison
    curve = seq["density_curve"]
    mid_idx = len(curve) // 2
    first_half_avg = sum(curve[:mid_idx]) / max(1, len(curve[:mid_idx]))
    second_half_avg = sum(curve[mid_idx:]) / max(1, len(curve[mid_idx:]))

    if second_half_avg > first_half_avg + 0.5:
        segment_trend = "higher in the second half"
    elif first_half_avg > second_half_avg + 0.5:
        segment_trend = "higher in the first half"
    else:
        segment_trend = "roughly equal in both halves"

    qa_pairs = [
        {
            "id": f"{split}_{seq_id}_q1_trend",
            "split": split,
            "sequence_id": seq_id,
            "category": "temporal_trend",
            "requires_temporal_order": True,
            "question": "Did the crowd size grow, shrink, or remain stable from the start to the end of the clip?",
            "answer": seq["trend"],
            "options": ["grew", "shrank", "remained stable"],
        },
        {
            "id": f"{split}_{seq_id}_q2_peak_timing",
            "split": split,
            "sequence_id": seq_id,
            "category": "temporal_localization",
            "requires_temporal_order": True,
            "question": "Did the crowd reach its peak density during the first half or the second half of the video?",
            "answer": peak_half,
            "options": ["first half", "second half"],
        },
        {
            "id": f"{split}_{seq_id}_q3_segment_comparison",
            "split": split,
            "sequence_id": seq_id,
            "category": "temporal_comparison",
            "requires_temporal_order": True,
            "question": "Was the average crowd density higher in the first half, higher in the second half, or roughly equal in both halves?",
            "answer": segment_trend,
            "options": [
                "higher in the first half",
                "higher in the second half",
                "roughly equal in both halves",
            ],
        },
        {
            "id": f"{split}_{seq_id}_q4_peak_count",
            "split": split,
            "sequence_id": seq_id,
            "category": "static_control_max",
            "requires_temporal_order": False,
            "question": "What was the maximum number of people observed in any single frame of this clip?",
            "answer": seq["peak_count"],
            "options": None,
        },
    ]

    return qa_pairs


if __name__ == "__main__":
    input_path = "data/processed/crowd_metadata.json"
    output_path = "data/processed/ps4_qa_benchmark.json"

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Missing {input_path}. Run parse_trajectories.py first.")

    with open(input_path, "r") as f:
        metadata = json.load(f)

    benchmark = {"summary": {}, "qa_pairs": []}

    for split, sequences in metadata.items():
        split_count = 0
        for seq in sequences:
            pairs = generate_qa_for_sequence(split, seq)
            benchmark["qa_pairs"].extend(pairs)
            split_count += len(pairs)
        benchmark["summary"][split] = {
            "sequences": len(sequences),
            "qa_pairs": split_count,
        }

    benchmark["summary"]["total_qa_pairs"] = len(benchmark["qa_pairs"])

    with open(output_path, "w") as f:
        json.dump(benchmark, f, indent=2)

    print(f"Phase 2 Complete! Generated {benchmark['summary']['total_qa_pairs']} QA pairs.")
    for split, stats in benchmark["summary"].items():
        if isinstance(stats, dict):
            print(f"  - [{split}]: {stats['sequences']} sequences -> {stats['qa_pairs']} QA pairs")
    print(f"Saved to: {output_path}")