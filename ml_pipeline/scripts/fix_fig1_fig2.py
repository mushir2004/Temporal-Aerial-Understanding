import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.4,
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
                    lw=1.0, title_size=6.3, body_size=5.6, title_color="#111111",
                    title_y=0.73, body_y=0.31):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h * title_y, title,
        ha="center", va="center", fontsize=title_size,
        fontweight="bold", color=title_color, linespacing=1.15, zorder=4
    )
    if body:
        ax.text(
            x + w / 2, y + h * body_y, body,
            ha="center", va="center", fontsize=body_size,
            color="#222222", linespacing=1.28, zorder=4
        )


def draw_lane(ax, x, y, w, h, label, ec="#999999", fc="#FAFAFA", text_color="#333333"):
    lane = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=0.8, linestyle="--", zorder=1
    )
    ax.add_patch(lane)
    ax.text(
        x + 0.16, y + h - 0.17, label,
        ha="left", va="center", fontsize=6.2,
        fontweight="bold", style="italic", color=text_color, zorder=2
    )


def draw_arrow(ax, x1, y1, x2, y2, ls="-", color="#2C3E50"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls=ls, mutation_scale=9),
        zorder=5
    )


def draw_ortho_arrow(ax, x1, y1, x2, y2, x_mid, ls="-", color="#2C3E50"):
    """Clean right-angle connector from (x1, y1) via x_mid to (x2, y2)."""
    ax.plot([x1, x_mid, x_mid], [y1, y1, y2], color=color, lw=1.0, ls=ls, zorder=4)
    draw_arrow(ax, x_mid, y2, x2, y2, ls=ls, color=color)


# ---------------------------------------------------------
# FIG 1: System Architecture & Evaluation Pipeline Diagram
# ---------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    # Left: Dataset Input
    draw_titled_box(
        ax, 0.12, 1.80, 2.28, 1.75,
        "DroneCrowd\nInput",
        "30 Test Clips\nStride s = 5\nRGB + GT Points",
        fc="#EBF2FA", ec="#1B4F72", lw=1.2,
        title_size=6.5, body_size=5.6, title_color="#1B4F72",
        title_y=0.74, body_y=0.31
    )

    # Lane A (Top): Raw VLM
    draw_lane(
        ax, 2.95, 3.65, 8.65, 1.55,
        "Path A: End-to-End Pixel Reasoning",
        ec="#B03A2E", fc="#FDF7F7", text_color="#922B21"
    )
    draw_titled_box(
        ax, 3.13, 3.80, 3.85, 1.02,
        "Uniform Keyframe Sampling",
        "4 Spaced Frames (512x512)\nOrdinal Markers (Frame 1..4)",
        fc="#FFFFFF", ec="#B03A2E", title_color="#922B21"
    )
    draw_titled_box(
        ax, 7.50, 3.80, 3.92, 1.02,
        "Raw Pixel-Based VLM (120B)",
        "nemotron-3.5-super-vl-120b\nDirect JSON (Temp = 0.0)",
        fc="#FADBD8", ec="#922B21", title_color="#78281F"
    )

    # Lane B (Middle): Neuro-Symbolic Grounding
    draw_lane(
        ax, 2.95, 1.80, 8.65, 1.55,
        "Path B: Neuro-Symbolic Grounding (30x Fewer Parameters)",
        ec="#117864", fc="#F4FBF9", text_color="#0E6251"
    )
    draw_titled_box(
        ax, 3.13, 1.95, 3.85, 1.02,
        "Off-the-Shelf Counters",
        "DM-Count (QNRF) / CSRNet (SHA)\nMoving Avg Smoothing (w = 5)",
        fc="#FFFFFF", ec="#117864", title_color="#0E6251"
    )
    draw_titled_box(
        ax, 7.50, 1.95, 3.92, 1.02,
        "Metadata-Grounded LLM (4B)",
        "nemotron-3.5-bolt-e4b (Text-Only)\nStructured JSON Density Curve",
        fc="#D1F2EB", ec="#117864", title_color="#0B5345"
    )

    # Bottom: Oracle & Perturbation Validation Controls
    draw_titled_box(
        ax, 2.95, 0.25, 8.65, 1.15,
        "Oracle Ground-Truth Curves & Validation Controls",
        "Ordered GT (100% Ceiling)   |   Random Frame Shuffling   |   Temporal Reversal",
        fc="#FEF9E7", ec="#9A7D0A", title_color="#7D6608",
        title_y=0.70, body_y=0.30
    )

    # Right: Programmatic QA Evaluator
    box_eval = FancyBboxPatch(
        (12.15, 0.70), 2.32, 3.95,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#F2F3F4", edgecolor="#2C3E50", linewidth=1.2, zorder=3
    )
    ax.add_patch(box_eval)
    ax.text(
        13.31, 4.10, "Programmatic\nTemporal QA\nBenchmark",
        ha="center", va="center", fontsize=6.5, fontweight="bold",
        color="#1B2631", linespacing=1.18, zorder=4
    )
    ax.plot([12.35, 14.27], [3.48, 3.48], color="#ABB2B9", lw=0.8, zorder=4)
    ax.text(
        12.32, 2.12,
        "1. temporal_trend\n   (net trajectory)\n\n"
        "2. temporal_loc.\n   (peak half)\n\n"
        "3. temporal_comp.\n   (half-clip mean)\n\n"
        "4. static_max\n   (exact peak)",
        ha="left", va="center", fontsize=5.6, color="#222222",
        linespacing=1.18, zorder=4
    )

    # Orthogonal Bus Routing: Input -> Paths
    x_bus_l = 2.68
    draw_ortho_arrow(ax, 2.40, 2.68, 3.13, 4.31, x_bus_l, color="#2C3E50")
    draw_ortho_arrow(ax, 2.40, 2.68, 3.13, 2.46, x_bus_l, color="#2C3E50")
    draw_ortho_arrow(ax, 2.40, 2.68, 2.95, 0.82, x_bus_l, ls="--", color="#7D6608")

    # Within-lane arrows
    draw_arrow(ax, 6.98, 4.31, 7.50, 4.31, color="#922B21")
    draw_arrow(ax, 6.98, 2.46, 7.50, 2.46, color="#0E6251")

    # Orthogonal Bus Routing: Paths -> Evaluator
    x_bus_r = 11.86
    draw_ortho_arrow(ax, 11.42, 4.31, 12.15, 3.60, x_bus_r, color="#922B21")
    draw_ortho_arrow(ax, 11.42, 2.46, 12.15, 2.46, x_bus_r, color="#0E6251")
    draw_ortho_arrow(ax, 11.60, 0.82, 12.15, 1.35, x_bus_r, ls="--", color="#7D6608")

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)

    # Panel (a): Absolute Counts
    ax1.axvspan(1, mid + 0.5, color="#EAECEE", alpha=0.55)
    ax1.axvline(mid + 0.5, color="#566573", linestyle=":", linewidth=0.9)

    l_gt, = ax1.plot(t, gt, color="#1B4F72", linewidth=1.6, marker="o", markersize=2.8, markevery=4, label="Ground Truth")
    handles = [l_gt]
    labels = ["Ground Truth"]

    if pr_raw is not None:
        l_raw, = ax1.plot(t, pr_raw, color="#B03A2E", linewidth=0.95, linestyle=":", alpha=0.75, label="CSRNet (Raw, Panel a)")
        handles.append(l_raw)
        labels.append("CSRNet (Raw, Panel a)")

    l_sm, = ax1.plot(t, pr_smooth, color="#117864", linewidth=1.6, linestyle="--", marker="s", markersize=2.8, markevery=4, label="CSRNet (Smoothed, w=5)")
    handles.append(l_sm)
    labels.append("CSRNet (Smoothed, w=5)")

    gt_pk_idx = int(np.argmax(gt))
    pr_pk_idx = int(np.argmax(pr_smooth))
    undercount_pct = round((1.0 - pr_smooth[pr_pk_idx] / gt[gt_pk_idx]) * 100)

    # Clean annotations inside open middle band (zero overlap with curves or legend)
    ax1.annotate(
        f"GT Peak: {int(gt[gt_pk_idx])}",
        xy=(t[gt_pk_idx], gt[gt_pk_idx]),
        xytext=(15, 152),
        fontsize=7.0, color="#1B4F72", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9)
    )
    ax1.annotate(
        f"Pred Peak: {int(pr_smooth[pr_pk_idx])}\n({undercount_pct}% Undercount)",
        xy=(t[pr_pk_idx], pr_smooth[pr_pk_idx]),
        xytext=(34, 92),
        fontsize=7.0, color="#117864", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#117864", lw=0.9)
    )

    # Double-headed scale-gap arrow illustrating systematic undercounting
    ax1.annotate(
        "", xy=(52, pr_smooth[51] + 5), xytext=(52, gt[51] - 5),
        arrowprops=dict(arrowstyle="<->", color="#7F8C8D", lw=0.8, ls="--")
    )
    ax1.text(50.5, (gt[51] + pr_smooth[51]) / 2, "Scale\nGap", ha="right", va="center",
             fontsize=6.3, color="#566573", style="italic")

    ax1.set_ylim(0, 265)
    ax1.text(mid * 0.5, 254, "First Half", ha="center", va="top", fontsize=6.8, color="#566573")
    ax1.text(mid + (len(t) - mid) * 0.5, 254, "Second Half", ha="center", va="top", fontsize=6.8, color="#566573")
    ax1.set_title(f"(a) Absolute Head Counts (Seq. {seq_name})")
    ax1.set_xlabel("Sampled Frame Index (stride = 5)")
    ax1.set_ylabel("Crowd Count (People)")
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (b): Normalized Relative Dynamics
    ax2.axvspan(1, mid + 0.5, color="#EAECEE", alpha=0.55)
    ax2.axvline(mid + 0.5, color="#566573", linestyle=":", linewidth=0.9)
    ax2.plot(t, gt_norm, color="#1B4F72", linewidth=1.6, marker="o", markersize=2.8, markevery=4)
    ax2.plot(t, pr_norm, color="#117864", linewidth=1.6, linestyle="--", marker="s", markersize=2.8, markevery=4)

    ax2.set_ylim(-0.06, 1.16)
    ax2.text(mid * 0.5, 1.12, "First Half (Peak)", ha="center", va="top", fontsize=6.8, color="#566573")
    ax2.text(mid + (len(t) - mid) * 0.5, 1.12, "Second Half (Decline)", ha="center", va="top", fontsize=6.8, color="#566573")
    ax2.set_title(f"(b) Min-Max Normalized Dynamics (Seq. {seq_name})")
    ax2.set_xlabel("Sampled Frame Index (stride = 5)")
    ax2.set_ylabel("Normalized Density [0, 1]")
    ax2.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)

    # Single shared legend centered cleanly above both subplots
    fig.legend(
        handles, labels,
        loc="outside upper center", ncol=len(handles),
        frameon=False, handlelength=2.2, columnspacing=1.6
    )

    save_fig(fig, "fig2_decoupling_curves")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Updated fig1 and fig2 in paper_figures/")
