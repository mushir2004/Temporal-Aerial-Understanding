import os
import sys
import glob
import json
import time
import base64
from io import BytesIO
from collections import defaultdict

from PIL import Image
from tqdm import tqdm
from openai import OpenAI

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


def encode_image_resized(path: str, max_side: int = 512) -> str:
    """Resizes a drone frame and returns a base64 JPEG data URL."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def parse_json_response(text: str) -> dict:
    """Extracts the JSON object from a model response."""
    text = text.strip()
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{") and p.endswith("}"):
                return json.loads(p)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        return json.loads(text[start : end + 1])
    return {}


def normalize(val) -> str:
    return str(val).strip().lower().rstrip(".")


def build_qa_prompt(qas: list) -> str:
    lines = [
        "Answer each question below. Return ONLY a valid JSON object mapping each category key to its exact short answer.",
        "Format rules:",
        "- For temporal_trend: strictly compare end_count vs start_count -> answer grew (end > start), shrank (end < start), or remained stable (end == start).",
        "- For temporal_localization: answer exactly: first half OR second half.",
        "- For temporal_comparison: answer exactly: higher in the first half, higher in the second half, or equal in both halves.",
        "- For static_control_max: answer with an integer only.",
        "",
        "Questions:",
    ]
    for q in qas:
        lines.append(f'- "{q["category"]}": {q["question"]}')
    return "\n".join(lines)


def query_raw_vlm(client: OpenAI, model: str, frame_paths: list, qas: list) -> dict:
    """Sends 4 evenly spaced keyframes + questions to the VLM."""
    idxs = [0, len(frame_paths) // 3, (2 * len(frame_paths)) // 3, len(frame_paths) - 1]
    content = [{"type": "text", "text": build_qa_prompt(qas)}]
    for i, idx in enumerate(idxs, 1):
        content.append({"type": "text", "text": f"Frame {i} of 4 (chronological order):"})
        content.append({
            "type": "image_url",
            "image_url": {"url": encode_image_resized(frame_paths[idx])},
        })
 
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0.0,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return parse_json_response(resp.choices[0].message.content or "{}")


def query_metadata_llm(client: OpenAI, model: str, pred_curve: list, qas: list) -> dict:
    """Sends structured CSRNet smoothed density curve + questions to the text LLM."""
    mid = len(pred_curve) // 2
    metadata_block = {
        "num_sampled_frames": len(pred_curve),
        "start_count": pred_curve[0],
        "end_count": pred_curve[-1],
        "peak_count": max(pred_curve),
        "peak_frame_index_1_based": pred_curve.index(max(pred_curve)) + 1,
        "first_half_avg": round(sum(pred_curve[:mid]) / max(1, mid), 2),
        "second_half_avg": round(sum(pred_curve[mid:]) / max(1, len(pred_curve) - mid), 2),
        "density_curve": pred_curve,
    }
    prompt = (
        "You are a temporal aerial crowd analyst. Use ONLY the provided crowd density metadata "
        "to answer the questions accurately.\n\n"
        f"Metadata:\n{json.dumps(metadata_block)}\n\n"
        f"{build_qa_prompt(qas)}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=2048,
    )
    return parse_json_response(resp.choices[0].message.content or "{}")


def run_phase3d(
    phase3b_path: str = "data/processed/phase3b_full_comparison.json",
    images_dir: str = "/mnt/d/Dataset/DroneCrowd/test_data/images",
    output_path: str = "data/processed/phase3d_genai_results.json",
    vlm_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
    llm_model: str = "nvidia/nemotron-3.5-bolt-e4b",
    max_sequences: int = 30,
):
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY is not set. Run: export NVIDIA_API_KEY='nvapi-...'")

    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)

    with open(phase3b_path, "r") as f:
        p3b = json.load(f)

    sequences = p3b["csrnet_smoothed_sequences"][:max_sequences]
    stats = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    logs = []

    for item in tqdm(sequences, desc="Phase 3D: Gen AI Benchmark"):
        raw_id = item["sequence_id"]
        seq_num = int(raw_id)
        gt_curve = item["gt_curve_sampled"]
        pred_curve = item["pred_curve_sampled"]

        gt_qas = generate_qa_for_sequence("test_data", recompute_metrics(raw_id, gt_curve))
        gt_ans = {q["category"]: normalize(q["answer"]) for q in gt_qas}

        frame_paths = sorted(glob.glob(os.path.join(images_dir, f"img{seq_num:03d}*.jpg")))

        # 1. Raw VLM (Zero-Shot)
        try:
            vlm_preds = query_raw_vlm(client, vlm_model, frame_paths, gt_qas)
        except Exception as e:
            print(f"[VLM Error seq {raw_id}]: {e}")
            vlm_preds = {}

        # 2. Metadata-Grounded LLM (CSRNet Smoothed)
        try:
            llm_preds = query_metadata_llm(client, llm_model, pred_curve, gt_qas)
        except Exception as e:
            print(f"[LLM Error seq {raw_id}]: {e}")
            llm_preds = {}

        for cat, truth in gt_ans.items():
            v_ans = normalize(vlm_preds.get(cat, ""))
            l_ans = normalize(llm_preds.get(cat, ""))

            stats["raw_vlm"][cat]["total"] += 1
            stats["raw_vlm"][cat]["correct"] += int(v_ans == truth)

            stats["metadata_llm"][cat]["total"] += 1
            stats["metadata_llm"][cat]["correct"] += int(l_ans == truth)

        logs.append({
            "sequence_id": raw_id,
            "ground_truth": gt_ans,
            "raw_vlm": vlm_preds,
            "metadata_llm": llm_preds,
        })
        time.sleep(0.5)  # Gentle rate-limit spacing

    summary = {}
    for sys_name in ("raw_vlm", "metadata_llm"):
        summary[sys_name] = {}
        for cat, vals in stats[sys_name].items():
            acc = (vals["correct"] / vals["total"] * 100) if vals["total"] else 0.0
            summary[sys_name][cat] = {
                "correct": vals["correct"],
                "total": vals["total"],
                "accuracy_pct": round(acc, 2),
            }

    result = {
        "dataset": "DroneCrowd (test_data)",
        "num_sequences": len(sequences),
        "vlm_model": vlm_model,
        "llm_model": llm_model,
        "summary": summary,
        "logs": logs,
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print("\n--- Phase 3D Complete: Raw VLM vs. Metadata-Grounded LLM ---")
    header = f"{'Category':24s} | {'Raw VLM':>10s} | {'Metadata LLM':>12s}"
    print(header)
    print("-" * len(header))
    for cat in summary["raw_vlm"].keys():
        v_acc = summary["raw_vlm"][cat]["accuracy_pct"]
        l_acc = summary["metadata_llm"][cat]["accuracy_pct"]
        print(f"{cat:24s} | {v_acc:9.2f}% | {l_acc:11.2f}%")
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    run_phase3d()