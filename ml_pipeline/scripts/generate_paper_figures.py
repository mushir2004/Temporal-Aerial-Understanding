import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# IEEE-compliant Matplotlib defaults (TrueType fonts for PDF eXpress, serif)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

OUT_DIR = Path("paper_figures")
OUT_DIR.mkdir(exist_ok=True)


def save_fig(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / stem}.pdf and .png")


def draw_titled_box(ax, x, y, w, h, title, body, fc="#F8F9FA", ec="#2C3E50",
                    lw=1.0, title_size=7.0, body_size=6.3, title_color="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2, y + h * 0.72, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, zorder=4
        )
        ax.text(
            x + w / 2, y + h * 0.31, body,
            ha="center", va="center", fontsize=body_size,
            color="#222222", linespacing=1.25, zorder=4
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, linespacing=1.25, zorder=4
        )


def draw_lane(ax, x, y, w, h, label, ec="#999999", fc="#FAFAFA", text_color="#333333"):
    lane = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=0.8, linestyle="--", zorder=1
    )
    ax.add_patch(lane)
    ax.text(
        x + 0.14, y + h - 0.16, label,
        ha="left", va="center", fontsize=6.6,
        fontweight="bold", style="italic", color=text_color, zorder=2
    )


def draw_arrow(ax, x1, y1, x2, y2, ls="-", color="#2C3E50"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls=ls, mutation_scale=10),
        zorder=5
    )


# ---------------------------------------------------------
# FIG 1: System Architecture & Evaluation Pipeline Diagram
# ---------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.25))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 5.25)
    ax.axis("off")

    # Left: Dataset Input
    draw_titled_box(
        ax, 0.15, 1.80, 2.25, 1.65,
        "DroneCrowd Input",
        "30 Test Sequences\nTemporal Stride s = 5\nRGB Frames + GT Points",
        fc="#EBF2FA", ec="#1B4F72", lw=1.2, title_color="#1B4F72"
    )

    # Lane A (Top): Raw VLM
    draw_lane(
        ax, 2.85, 3.55, 8.15, 1.50,
        "Path A: End-to-End Pixel Reasoning",
        ec="#B03A2E", fc="#FDF7F7", text_color="#922B21"
    )
    draw_titled_box(
        ax, 3.05, 3.70, 3.20, 0.98,
        "Uniform Keyframe Sampling",
        "4 Evenly Spaced Frames (512x512)\nOrdinal Markers (Frame 1..4)",
        fc="#FFFFFF", ec="#B03A2E", title_color="#922B21"
    )
    draw_titled_box(
        ax, 6.85, 3.70, 3.95, 0.98,
        "Raw Pixel-Based VLM (120B)",
        "nemotron-3.5-super-vl-120b\nDirect JSON (Temp = 0.0)",
        fc="#FADBD8", ec="#922B21", title_color="#78281F"
    )

    # Lane B (Middle): Neuro-Symbolic Grounding
    draw_lane(
        ax, 2.85, 1.75, 8.15, 1.50,
        "Path B: Neuro-Symbolic Grounding (30x Fewer Parameters)",
        ec="#117864", fc="#F4FBF9", text_color="#0E6251"
    )
    draw_titled_box(
        ax, 3.05, 1.90, 3.20, 0.98,
        "Off-the-Shelf Crowd Counters",
        "DM-Count (QNRF) / CSRNet (SHA)\n+ Moving Avg Smoothing (w = 5)",
        fc="#FFFFFF", ec="#117864", title_color="#0E6251"
    )
    draw_titled_box(
        ax, 6.85, 1.90, 3.95, 0.98,
        "Metadata-Grounded LLM (4B)",
        "nemotron-3.5-bolt-e4b (Text-Only)\nStructured JSON Density Curve",
        fc="#D1F2EB", ec="#117864", title_color="#0B5345"
    )

    # Bottom: Oracle & Perturbation Validation Controls
    draw_titled_box(
        ax, 2.85, 0.25, 8.15, 1.12,
        "Oracle Ground-Truth Curves & Validation Controls",
        "Ordered GT (100% Ceiling)   |   Random Frame Shuffling   |   Temporal Reversal",
        fc="#FEF9E7", ec="#9A7D0A", title_color="#7D6608"
    )

    # Right: Programmatic QA Evaluator
    box_eval = FancyBboxPatch(
        (11.45, 0.85), 2.40, 3.55,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#F2F3F4", edgecolor="#2C3E50", linewidth=1.2, zorder=3
    )
    ax.add_patch(box_eval)
    ax.text(12.65, 3.88, "Programmatic\nTemporal QA\nBenchmark", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#1B2631", zorder=4)
    ax.plot([11.70, 13.60], [3.22, 3.22], color="#ABB2B9", lw=0.8, zorder=4)
    ax.text(
        11.65, 2.05,
        "1. temporal_trend\n   (net trajectory)\n\n"
        "2. temporal_loc.\n   (peak half)\n\n"
        "3. temporal_comp.\n   (half-clip mean)\n\n"
        "4. static_max\n   (exact peak)",
        ha="left", va="center", fontsize=6.1, color="#222222", linespacing=1.15, zorder=4
    )

    # Clean orthogonal / routed arrows
    # Input -> Paths
    draw_arrow(ax, 2.40, 2.95, 3.05, 4.19)
    draw_arrow(ax, 2.40, 2.62, 3.05, 2.39)
    draw_arrow(ax, 2.40, 2.15, 2.85, 0.81, ls="--")

    # Within Lanes
    draw_arrow(ax, 6.25, 4.19, 6.85, 4.19, color="#922B21")
    draw_arrow(ax, 6.25, 2.39, 6.85, 2.39, color="#0E6251")

    # Paths -> Evaluator
    draw_arrow(ax, 10.80, 4.19, 11.45, 3.50, color="#922B21")
    draw_arrow(ax, 10.80, 2.39, 11.45, 2.62, color="#0E6251")
    draw_arrow(ax, 11.00, 0.81, 11.45, 1.55, ls="--", color="#7D6608")

    save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------
# FIG 2: Count-vs-Temporal Decoupling Curve (Sequence 00011)
# ---------------------------------------------------------
def get_seq_id(item):
    for k in ("sequence_id", "seq_id", "sequence", "id", "name"):
        if k in item:
            return str(item[k])
    return ""


def make_fig2():
    data_path = Path("data/processed/phase3b_full_comparison.json")
    d = json.load(open(data_path))

    smooth_list = d["csrnet_smoothed_sequences"]
    seq_smooth = next((s for s in smooth_list if "00011" in get_seq_id(s)), smooth_list[0])
    seq_name = get_seq_id(seq_smooth) or "00011"

    gt = np.array(seq_smooth["gt_curve_sampled"], dtype=float)
    pr_smooth = np.array(seq_smooth["pred_curve_sampled"], dtype=float)

    pr_raw = None
    for raw_key in ("csrnet_raw_sequences", "csrnet_sequences"):
        if raw_key in d:
            raw_list = d[raw_key]
            seq_raw = next((s for s in raw_list if get_seq_id(s) == seq_name), raw_list[0])
            pr_raw = np.array(seq_raw["pred_curve_sampled"], dtype=float)
            break

    t = np.arange(1, len(gt) + 1)
    mid = len(gt) // 2

    def minmax(arr):
        denom = np.max(arr) - np.min(arr)
        return (arr - np.min(arr)) / denom if denom > 0 else np.zeros_like(arr)

    gt_norm = minmax(gt)
    pr_norm = minmax(pr_smooth)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.65), constrained_layout=True)

    # Panel (a): Absolute Counts
    ax1.axvspan(1, mid + 0.5, color="#EAECEE", alpha=0.55)
    ax1.axvline(mid + 0.5, color="#566573", linestyle=":", linewidth=0.9)
    ax1.plot(t, gt, color="#1B4F72", linewidth=1.6, marker="o", markersize=2.8, markevery=4, label="Ground Truth")
    if pr_raw is not None:
        ax1.plot(t, pr_raw, color="#B03A2E", linewidth=0.9, linestyle=":", alpha=0.70, label="CSRNet (Raw)")
    ax1.plot(t, pr_smooth, color="#117864", linewidth=1.6, linestyle="--", marker="s", markersize=2.8, markevery=4, label="CSRNet (Smoothed, w=5)")

    gt_pk_idx = int(np.argmax(gt))
    pr_pk_idx = int(np.argmax(pr_smooth))

    # Place annotations cleanly inside the open white band between curves (y = 75..175)
    ax1.annotate(
        f"GT Peak: {int(gt[gt_pk_idx])}",
        xy=(t[gt_pk_idx], gt[gt_pk_idx]),
        xytext=(t[gt_pk_idx] + 7, 162),
        fontsize=6.9, color="#1B4F72", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9)
    )
    ax1.annotate(
        f"Pred Peak: {int(pr_smooth[pr_pk_idx])}\n(~51% Undercount)",
        xy=(t[pr_pk_idx], pr_smooth[pr_pk_idx]),
        xytext=(35, 78),
        fontsize=6.9, color="#117864", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#117864", lw=0.9)
    )

    ax1.set_ylim(0, 265)
    ax1.text(mid * 0.5, 254, "First Half", ha="center", va="top", fontsize=6.8, color="#566573")
    ax1.text(mid + (len(t) - mid) * 0.5, 254, "Second Half", ha="center", va="top", fontsize=6.8, color="#566573")
    ax1.set_title(f"(a) Absolute Head Counts (Seq. {seq_name})")
    ax1.set_xlabel("Sampled Frame Index (stride = 5)")
    ax1.set_ylabel("Crowd Count (People)")
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    # Place legend in open middle-left gap (no curve overlap)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.43), frameon=True, framealpha=0.95)

    # Panel (b): Normalized Relative Dynamics
    ax2.axvspan(1, mid + 0.5, color="#EAECEE", alpha=0.55)
    ax2.axvline(mid + 0.5, color="#566573", linestyle=":", linewidth=0.9)
    ax2.plot(t, gt_norm, color="#1B4F72", linewidth=1.6, marker="o", markersize=2.8, markevery=4, label="Ground Truth (Norm.)")
    ax2.plot(t, pr_norm, color="#117864", linewidth=1.6, linestyle="--", marker="s", markersize=2.8, markevery=4, label="CSRNet Smooth (Norm.)")

    ax2.set_ylim(-0.06, 1.16)
    ax2.text(mid * 0.5, 1.12, "First Half (Peak)", ha="center", va="top", fontsize=6.8, color="#566573")
    ax2.text(mid + (len(t) - mid) * 0.5, 1.12, "Second Half (Decline)", ha="center", va="top", fontsize=6.8, color="#566573")
    ax2.set_title(f"(b) Min-Max Normalized Dynamics (Seq. {seq_name})")
    ax2.set_xlabel("Sampled Frame Index (stride = 5)")
    ax2.set_ylabel("Normalized Density [0, 1]")
    ax2.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)

    save_fig(fig, "fig2_decoupling_curves")


# ---------------------------------------------------------
# FIG 3: Master Benchmark Grouped Bar Chart
# ---------------------------------------------------------
def make_fig3():
    categories = [
        "Temporal\nTrend",
        "Temporal\nLocalization",
        "Temporal\nComparison",
        "Static Control\n(Max Count)"
    ]

    systems = {
        "Oracle Shuffled":       [41.48, 68.59, 34.72, 100.00],
        "DM-Count (Smooth)":     [46.67, 63.33, 33.33,   0.00],
        "CSRNet (Smooth)":       [56.67, 50.00, 33.33,   3.33],
        "Raw VLM (120B)":        [ 0.00, 60.00,  6.67,   0.00],
        "Metadata LLM (4B)":     [56.67, 53.33, 50.00,   3.33],
    }

    colors = ["#BDC3C7", "#5DADE2", "#2E86C1", "#CD6155", "#148F77"]
    hatches = ["///", "...", "\\\\\\", "xxx", ""]

    x = np.arange(len(categories))
    n_sys = len(systems)
    width = 0.155

    fig, ax = plt.subplots(figsize=(7.2, 2.75), constrained_layout=True)

    for idx, (label, vals) in enumerate(systems.items()):
        offset = (idx - (n_sys - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=label,
            color=colors[idx],
            edgecolor="#222222",
            linewidth=0.6,
            hatch=hatches[idx]
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.8,
                f"{v:.1f}" if v not in (0.0, 100.0) else f"{int(v)}",
                ha="center", va="bottom",
                fontsize=6.3,
                fontweight="bold" if label == "Metadata LLM (4B)" else "normal",
                color="#111111"
            )

    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.15),
        ncol=5, frameon=False, handlelength=1.4, columnspacing=0.9
    )

    save_fig(fig, "fig3_benchmark_comparison")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Regenerated all 3 IEEE figures in paper_figures/")
