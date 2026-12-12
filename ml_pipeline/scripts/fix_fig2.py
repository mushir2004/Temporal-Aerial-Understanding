import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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
    halo = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82)

    # ---------------------------------------------------------
    # Panel (a): Absolute Head Counts
    # ---------------------------------------------------------
    ax1.axvspan(1, mid + 0.5, color="#EAECEE", alpha=0.50)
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
    mean_gap = int(round(np.mean(gt - pr_smooth)))

    # 1) GT Peak callout — cleanly inside first half, clear of divider
    ax1.annotate(
        f"GT Peak: {int(gt[gt_pk_idx])}",
        xy=(t[gt_pk_idx], gt[gt_pk_idx]),
        xytext=(11, 154),
        fontsize=6.9, color="#1B4F72", fontweight="bold", bbox=halo,
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9, shrinkB=3)
    )

    # 2) Pred Peak callout — isolated in open lower-left band
    ax1.annotate(
        f"Pred Peak: {int(pr_smooth[pr_pk_idx])}\n({undercount_pct}% Undercount)",
        xy=(t[pr_pk_idx], pr_smooth[pr_pk_idx]),
        xytext=(3, 94),
        fontsize=6.8, color="#117864", fontweight="bold", bbox=halo,
        arrowprops=dict(arrowstyle="->", color="#117864", lw=0.9, shrinkB=3)
    )

    # 3) Systematic Scale Gap — isolated cleanly in the right half
    gap_idx = 49  # frame index 50
    ax1.annotate(
        "",
        xy=(t[gap_idx], pr_smooth[gap_idx] + 6),
        xytext=(t[gap_idx], gt[gap_idx] - 6),
        arrowprops=dict(arrowstyle="<->", color="#566573", lw=0.9, ls="--")
    )
    ax1.text(
        t[gap_idx] - 2.0,
        (gt[gap_idx] + pr_smooth[gap_idx]) / 2.0,
        f"Systematic\nScale Gap\n(Mean: -{mean_gap})",
        ha="right", va="center", fontsize=6.4, color="#424949",
        style="italic", bbox=halo
    )

    ax1.set_ylim(0, 265)
    ax1.set_xlim(0, len(t) + 2)
    ax1.text(mid * 0.5, 254, "First Half", ha="center", va="top", fontsize=6.8, color="#566573")
    ax1.text(mid + (len(t) - mid) * 0.5, 254, "Second Half", ha="center", va="top", fontsize=6.8, color="#566573")
    ax1.set_title(f"(a) Absolute Head Counts (Seq. {seq_name})")
    ax1.set_xlabel("Sampled Frame Index (stride = 5)")
    ax1.set_ylabel("Crowd Count (People)")
    ax1.grid(True, linestyle="--", alpha=0.30, linewidth=0.5)

    # ---------------------------------------------------------
    # Panel (b): Min-Max Normalized Relative Dynamics
    # ---------------------------------------------------------
    ax2.axvspan(1, mid + 0.5, color="#EAECEE", alpha=0.50)
    ax2.axvline(mid + 0.5, color="#566573", linestyle=":", linewidth=0.9)
    ax2.plot(t, gt_norm, color="#1B4F72", linewidth=1.6, marker="o", markersize=2.8, markevery=4)
    ax2.plot(t, pr_norm, color="#117864", linewidth=1.6, linestyle="--", marker="s", markersize=2.8, markevery=4)

    # Compact QA-match summary box inside empty lower-left pocket
    ax2.text(
        0.03, 0.05,
        "Temporal QA (Preserved):\n"
        "• Trend: shrank (Match)\n"
        "• Peak: 1st half (Match)\n"
        "• Comp: 1st > 2nd (Match)",
        transform=ax2.transAxes,
        ha="left", va="bottom",
        fontsize=6.3, color="#1B2631", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#BDC3C7", lw=0.7, alpha=0.92)
    )

    ax2.set_ylim(-0.06, 1.16)
    ax2.set_xlim(0, len(t) + 2)
    ax2.text(mid * 0.5, 1.12, "First Half (Peak)", ha="center", va="top", fontsize=6.8, color="#566573")
    ax2.text(mid + (len(t) - mid) * 0.5, 1.12, "Second Half (Decline)", ha="center", va="top", fontsize=6.8, color="#566573")
    ax2.set_title(f"(b) Min-Max Normalized Dynamics (Seq. {seq_name})")
    ax2.set_xlabel("Sampled Frame Index (stride = 5)")
    ax2.set_ylabel("Normalized Density [0, 1]")
    ax2.grid(True, linestyle="--", alpha=0.30, linewidth=0.5)

    # Shared top legend
    fig.legend(
        handles, labels,
        loc="outside upper center", ncol=len(handles),
        frameon=False, handlelength=2.2, columnspacing=1.6
    )

    fig.savefig(OUT_DIR / "fig2_decoupling_curves.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig2_decoupling_curves.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Updated: paper_figures/fig2_decoupling_curves.pdf and .png")


if __name__ == "__main__":
    make_fig2()
