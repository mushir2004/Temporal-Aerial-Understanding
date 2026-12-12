# Decoupling Count from Dynamics: Benchmarking Temporal Aerial Crowd Understanding with Neuro-Symbolic Grounding

[![Dataset](https://img.shields.io/badge/Dataset-DroneCrowd%20(Test%20Split)-blue.svg)](#dataset--evaluation-protocol)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20NVIDIA%20NIM-76B900.svg)](#quickstart--reproduction)
[![Models](https://img.shields.io/badge/Models-CSRNet%20%7C%20DM--Count%20%7C%20Nemotron--3.5-orange.svg)](#experimental-results)
[![Paper](https://img.shields.io/badge/Format-IEEE%20Conference-informational.svg)](#citation)

**Official repository and benchmark suite for our IEEE study on temporal crowd reasoning in unmanned aerial vehicle (UAV) video.**

Conventional aerial crowd-counting benchmarks evaluate models almost exclusively through static, per-frame metrics such as **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)**. While static metrics quantify head-count accuracy on isolated frames, they fail to measure whether a model understands how a crowd evolves over time—such as whether a gathering is expanding or dispersing, when peak congestion occurs, or which half of a video clip exhibits higher crowd density.

This project introduces a validated **programmatic temporal question-answering (QA) benchmark** on the **DroneCrowd** dataset and compares off-the-shelf density estimators, temporal smoothing, end-to-end pixel-level Vision-Language Models (VLMs), and a modular **neuro-symbolic metadata-grounded LLM pipeline**.

---

## Core Findings at a Glance

1. **Count-vs-Temporal Decoupling:** Off-the-shelf ground-level counters suffer a systematic **$\sim$51% undercounting bias** on top-down drone imagery (CSRNet smoothed MAE `77.96`; predicted mean `67.09` vs. ground-truth mean `137.18`), collapsing exact peak-count accuracy to `0.00%–3.33%`. However, because the error behaves largely as a consistent downward scale shift, relative rise-and-fall trajectories partially survive (`56.67%` trend accuracy).
2. **Aerial Perception Is the Bottleneck—Not Language Reasoning:** A **120B-parameter raw VLM** (`nemotron-3.5-super-vl-120b-a12b`) inspecting RGB keyframes collapses on fine aerial crowd dynamics (`0.00%` trend, `6.67%` comparison), whereas a **4B-parameter text LLM** (`nemotron-3.5-bolt-e4b`, **$30\times$ fewer parameters**) grounded in smoothed CSRNet density curves reaches **`56.67%` trend** and **`50.00%` comparison** accuracy.
3. **Chronological Sensitivity Verified:** Randomly shuffling frame order degrades oracle temporal accuracy by **`31.41%` to `65.28%`** (and reversing sequence order drops directional trend accuracy to `9.86%`), while the order-invariant maximum-count control remains at **`100.00%`**.

---

## System Architecture

<p align="center">
  <img src="paper_figures/fig1_architecture.png" alt="Three-stage evaluation pipeline for temporal aerial crowd understanding on DroneCrowd" width="95%">
</p>

> **Figure 1:** Three-stage evaluation pipeline on DroneCrowd (`test_data`, stride $s = 5$). **Path A** feeds four uniform $512 \times 512$ RGB keyframes directly into a 120B raw VLM; **Path B** extracts smoothed density curves via an off-the-shelf crowd counter and passes structured JSON summaries to a 4B text LLM; the **Oracle Control Path** validates chronological sensitivity via ordered, shuffled, and reversed ground-truth curves.

### Interactive Pipeline Flow (Mermaid)

```mermaid
flowchart LR
    V["Aerial Video Sequence<br/>(DroneCrowd, stride s = 5)"] --> GT["Ground-Truth Head Counts<br/>C = (c_1, ..., c_T)"]
    V --> PA["Path A: Raw Pixel VLM<br/>(4 Keyframes, 512x512)"]
    V --> DE["Density Estimator<br/>(CSRNet / DM-Count)"]

    GT --> OC["Oracle Controls<br/>(Ordered / Shuffled / Reversed)"]
    DE --> SM["Moving Average Filter<br/>(Window w = 5)"]
    SM --> JS["Structured JSON Summary<br/>(Curve + Half-Clip Stats)"]
    JS --> PB["Path B: 4B Text LLM<br/>(nemotron-3.5-bolt-e4b)"]

    PA --> VLM["120B Multimodal VLM<br/>(nemotron-3.5-super-vl-120b)"]

    OC --> QA["Programmatic 4-Task<br/>Temporal QA Evaluator"]
    VLM --> QA
    PB --> QA
```

---

## Programmatic Temporal QA Formulation

For each video sequence sampled at temporal stride $s = 5$ frames yielding $T$ ordered frames $\{I_1, I_2, \dots, I_T\}$ and head counts $C = (c_1, c_2, \dots, c_T)$, the sequence is partitioned at its temporal midpoint $M = \lfloor T/2 \rfloor$ into a first half $H_1 = \{1, \dots, M\}$ and second half $H_2 = \{M+1, \dots, T\}$. Four deterministic QA pairs are generated per clip:

| Task ID | Diagnostic Question | Mathematical Definition | Answer Space |
| :--- | :--- | :--- | :--- |
| **`temporal_trend`** | Net directional crowd change from start to end of the clip | $c_T > c_1 \Rightarrow \text{grew}$; $c_T < c_1 \Rightarrow \text{shrank}$; $c_T = c_1 \Rightarrow \text{remained stable}$ | `grew`, `shrank`, `remained stable` |
| **`temporal_localization`** | Half-clip containing the global peak frame $t^* = \arg\max_t c_t$ | $t^* \le M \Rightarrow \text{first half}$; $t^* > M \Rightarrow \text{second half}$ | `first half`, `second half` |
| **`temporal_comparison`** | Comparison of first-half mean $\mu_1$ vs. second-half mean $\mu_2$ ($\delta = 0.5$) | $\mu_1 > \mu_2 + \delta \Rightarrow \text{1st}$; $\mu_2 > \mu_1 + \delta \Rightarrow \text{2nd}$; else $\text{roughly equal}$ | `higher in the first half`, `higher in the second half`, `roughly equal in both halves` |
| **`static_control_max`** | Non-temporal control querying the exact integer peak head count | $y_{\max} = \max_{t \in \{1,\dots,T\}} c_t$ | Integer ($\mathbb{Z}_{\ge 0}$) |

To ensure tasks cannot be solved via single-frame spatial shortcuts, ground-truth count curves are evaluated under two ordering perturbations prior to model benchmarking:
* **Random Frame Shuffling ($\pi$):** Applies a uniform random permutation $C_{\text{shuf}} = (c_{\pi(1)}, \dots, c_{\pi(T)})$.
* **Chronological Reversal:** Inverts sequence order $C_{\text{rev}} = (c_T, c_{T-1}, \dots, c_1)$.

---

## Experimental Results

### Table 1: Programmatic QA Benchmark Validation under Frame-Order Shuffling (Oracle Ground Truth)

| QA Category | Ordered | Shuffled | Accuracy Drop | Diagnostic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `temporal_trend` | 100.00% | 41.48% | `-58.52%` | Strictly depends on chronological endpoints (reversal drops to `9.86%`). |
| `temporal_localization` | 100.00% | 68.59% | `-31.41%` | Order-sensitive, but reveals a binary class prior favoring the first half. |
| `temporal_comparison` | 100.00% | 34.72% | `-65.28%` | Strongly reliant on chronological ordering across sequence halves. |
| `static_control_max` | 100.00% | 100.00% | `0.00%` | Order-invariant control behaves identically under permutation. |

---

### Table 2: Master Benchmark Results on DroneCrowd `test_data` (30 Sequences, Stride $s = 5$)

*Best non-oracle scores in each column are highlighted in **bold**.*

| System / Model | MAE $\downarrow$ | Temporal Trend | Temporal Localization | Temporal Comparison | Static Control (Max Count) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Oracle Ground Truth (Ordered) | 0.00 | 100.00% | 100.00% | 100.00% | 100.00% |
| Oracle Shuffled Control | — | 41.48% | 68.59% | 34.72% | 100.00% |
| **DM-Count (Raw)** | 97.36 | 50.00% | 56.67% | 30.00% | 0.00% |
| **DM-Count (Smoothed, $w=5$)** | 97.05 | 46.67% | **63.33%** | 33.33% | 0.00% |
| **CSRNet (Raw)** | 78.12 | 46.67% | 53.33% | 33.33% | 0.00% |
| **CSRNet (Smoothed, $w=5$)** | **77.96** | **56.67%** | 50.00% | 33.33% | **3.33%** |
| **Raw VLM (`nemotron-3.5-super-vl-120b`)** | — | 0.00% | 60.00% | 6.67% | 0.00% |
| **Metadata-Grounded LLM (`nemotron-3.5-bolt-e4b`)** | — | **56.67%** | 53.33% | **50.00%** | **3.33%** |

---

## Detailed Analysis & Visual Walkthrough

### 1. Count-vs-Temporal Decoupling

<p align="center">
  <img src="paper_figures/fig2_decoupling_curves.png" alt="Count-vs-temporal decoupling on DroneCrowd sequence 00011" width="95%">
</p>

> **Figure 2:** Count-vs-temporal decoupling on DroneCrowd sequence `00011`. **(a)** Smoothed CSRNet systematically underestimates absolute ground-truth counts (predicted peak `44` vs. ground-truth peak `214`), causing exact maximum-count failure. **(b)** After min-max normalization, the relative first-half peak and subsequent decline closely track the ground-truth trajectory.

* Across all sampled test frames, ground-truth counts span `40–267` people (mean `137.18`, median `112.5`), whereas smoothed CSRNet predicts `6–199` (mean `67.09`, median `49.0`)—an average **$\sim$51% undercount**.
* Because this cross-domain shift scales counts downward without destroying relative ordering, static MAE alone understates a density estimator's utility for temporal trend and peak-half reasoning.

---

### 2. Raw 120B VLM vs. 4B Metadata-Grounded LLM

<p align="center">
  <img src="paper_figures/fig3_benchmark_comparison.png" alt="Accuracy comparison across all four programmatic QA categories" width="92%">
</p>

> **Figure 3:** Accuracy comparison across all four QA categories on 30 DroneCrowd test sequences. Grounding a 4B text LLM in smoothed CSRNet curves outperforms the 120B raw VLM by **`+56.67` percentage points** on `temporal_trend` and **`+43.33` percentage points** on `temporal_comparison`.

* **Why the 120B VLM Fails on Aerial Pixels:** At high drone altitudes, dense human heads compress into low-contrast blobs that fall below effective visual tokenization resolution. Consequently, the 120B VLM repeatedly defaults to `remained stable` (`0.00%` trend accuracy). Its `60.00%` score on `temporal_localization` reflects the underlying binary class prior (`68.59%` shuffled oracle) rather than true visual tracking.
* **Why the 4B LLM Surpasses Deterministic CSRNet on `temporal_comparison` (`50.00%` vs. `33.33%`):**
  * The programmatic evaluator enforces a fixed absolute dead-zone of $\delta = 0.5$ people (`roughly equal in both halves` when $\vert{}\mu_1 - \mu_2\vert{} \le 0.5$).
  * Because $\sim$51% undercounting compresses real half-clip count differences in absolute scale, **7 test sequences** (`00015`, `00016`, `00044`, `00069`, `00070`, `00074`, `00082`) shrink inside $\vert{}\tilde{\mu}_1 - \tilde{\mu}_2\vert{} \le 0.5$ and are bucketed into `roughly equal in both halves` by the programmatic rule (scoring `0/7`).
  * Comparing the reported half-clip means $\tilde{\mu}_1$ and $\tilde{\mu}_2$ directly without this fixed absolute cutoff enables the 4B LLM to recover directional matches on **5 of those 7 clips** (`00016`, `00044`, `00069`, `00070`, `00082`), raising accuracy from `10/30` (`33.33%`) to `15/30` (`50.00%`).

---

### 3. Limits of Post-Hoc Temporal Smoothing

To separate single-frame prediction jitter from sustained interval-level undercounting, raw frame counts $\hat{c}_t$ are filtered using a centered moving average of window length $w = 5$:

$$\tilde{c}_t = \mathrm{round}\!\left(\frac{1}{\vert{}\mathcal{W}_t\vert{}} \sum_{k \in \mathcal{W}_t} \hat{c}_k\right), \quad \mathcal{W}_t = \{k \in \{1,\dots,T\} : \vert{}k - t\vert{} \le \lfloor w/2 \rfloor\}$$

* **What Smoothing Fixes:** Suppressing boundary spikes raises CSRNet `temporal_trend` by **`+10.00` percentage points** (`46.67%` $\rightarrow$ `56.67%`) and DM-Count `temporal_localization` by **`+6.66` percentage points** (`56.67%` $\rightarrow$ `63.33%`).
* **What Smoothing Cannot Fix:** `temporal_comparison` stays flat at **`33.33%`** for both smoothed counters. Because half-clip means already average out frame-to-frame jitter, remaining errors stem from sustained interval-level undercounting caused by altitude or illumination shifts.
* **Localization Edge Case (`00043`):** On sequence `00043`, smoothed CSRNet peaked at sampled frame `26/60` (`first half`), whereas ground truth peaked in the second half; the 4B LLM predicted `second half` from the sequence profile, accounting for the `+1` sequence gain (`50.00%` $\rightarrow$ `53.33%`).

---

## Dataset & Evaluation Protocol

| Parameter | Specification |
| :--- | :--- |
| **Dataset** | DroneCrowd (`test_data`: 30 sequences; full dataset: 112 sequences, 33,600 frames) |
| **Temporal Sampling** | Stride $s = 5$ frames ($T \approx 60$ sampled frames per sequence) |
| **Ground-Truth Density** | `40–267` people/frame (mean `137.18`, median `112.5`) |
| **CSRNet (Smoothed) Range** | `6–199` people/frame (mean `67.09`, median `49.0`; e.g., peak `31` vs. `156` on seq `00015`) |
| **Vision Inference** | Zero-shot PyTorch inference (UCF-QNRF weights for DM-Count; ShanghaiTech Part A for CSRNet) on RTX 4060 |
| **Raw VLM Input** | $K = 4$ uniform keyframes at 1-based indices $\{1, \lfloor T/3 \rfloor + 1, \lfloor 2T/3 \rfloor + 1, T\}$, resized to $512 \times 512$ |
| **Generative Decoding** | NVIDIA NIM endpoints, `temperature=0.0`, strict JSON schema, `enable_thinking=False` |

---

## Scope Limitations & Future Roadmap

* **Zero-Shot Vision Baselines:** Both DM-Count and CSRNet are evaluated zero-shot using ground-level weights without fine-tuning on DroneCrowd's 82 training sequences. Fine-tuning lightweight density estimators with an explicit temporal consistency loss is the primary next step to close the perception gap.
* **VLM Sampling & Resolution Trade-Off:** The 120B VLM inspects four uniform $512 \times 512$ keyframes to fit standard API budgets; denser keyframe sampling ($K = 8$ or $16$) or high-resolution tiled crops may shift pixel-level VLM behavior at higher inference cost.
* **Scene-Attribute Stratification & Ablations:** Planned extensions include expanding zero-shot evaluation across all 112 DroneCrowd clips, stratifying accuracy by illumination, altitude/scale, and crowd density tags, and running a raw-curve-only LLM ablation without pre-aggregated half-clip summary statistics.

---

## Repository Structure

```text
temporal_aerial_understanding/
├── data/
│   └── processed/
│       ├── phase3b_full_comparison.json   # Raw & smoothed (w=5) vision baseline curves & QA metrics
│       └── phase3d_genai_results.json     # 120B Raw VLM vs. 4B Metadata-Grounded LLM logs & summary
├── ml_pipeline/
│   └── scripts/
│       ├── parse_trajectories.py          # DroneCrowd annotation parser (stride s=5)
│       ├── generate_qa.py                 # Deterministic 4-task QA benchmark generator
│       ├── shuffle_control.py             # Frame-shuffling and chronological reversal controls
│       ├── benchmark_baseline.py          # Zero-shot DM-Count & CSRNet evaluation
│       ├── benchmark_csrnet_smoothing.py  # Centered moving average (w=5) smoothing evaluation
│       └── benchmark_genai_qa.py          # NVIDIA NIM evaluation (Raw VLM vs. Metadata-Grounded LLM)
├── paper_figures/
│   ├── fig1_architecture.{pdf,png}        # Three-stage evaluation pipeline diagram
│   ├── fig2_decoupling_curves.{pdf,png}   # Sequence 00011 raw vs. min-max normalized decoupling plot
│   └── fig3_benchmark_comparison.{pdf,png}# Cross-pipeline accuracy bar chart
└── README.md
```

---

## Quickstart & Reproduction

### 1. Environment Setup (Linux / WSL2)

```bash
git clone [https://github.com/mushir2004/temporal_aerial_understanding.git](https://github.com/mushir2004/temporal_aerial_understanding.git)
cd temporal_aerial_understanding

python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy pandas matplotlib scipy openai
```

### 2. Configure NVIDIA NIM API Access

Set your NVIDIA NIM API key to run the generative VLM/LLM evaluations (`temperature=0.0`, deterministic JSON schema mode):

```bash
export NVIDIA_API_KEY="nvapi-your-key-here"
```

### 3. Run Benchmark & Validation Pipeline

```bash
# 1. Generate programmatic QA pairs & validate shuffling/reversal controls
python ml_pipeline/scripts/generate_qa.py
python ml_pipeline/scripts/shuffle_control.py

# 2. Run zero-shot vision baselines & w=5 temporal smoothing
python ml_pipeline/scripts/benchmark_baseline.py
python ml_pipeline/scripts/benchmark_csrnet_smoothing.py

# 3. Evaluate 120B Raw VLM vs. 4B Metadata-Grounded LLM
python ml_pipeline/scripts/benchmark_genai_qa.py
```

---

## Citation

If you find this benchmark or analysis useful in your research, please cite:

```bibtex
@inproceedings{alam2026decoupling,
  author    = {Md Mushir Alam},
  title     = {Decoupling Count from Dynamics: Benchmarking Temporal Aerial Crowd Understanding with Neuro-Symbolic Grounding},
  booktitle = {Proc. IEEE Conf.},
  year      = {2026}
}
```