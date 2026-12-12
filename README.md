# Decoupling Count from Dynamics: Benchmarking Temporal Aerial Crowd Understanding with Neuro-Symbolic Grounding

[![Dataset](https://img.shields.io/badge/Dataset-DroneCrowd%20(Test%20Split)-blue.svg)](#dataset--experimental-setup)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20NVIDIA%20NIM-76B900.svg)](#quickstart--reproduction)
[![Models](https://img.shields.io/badge/Models-CSRNet%20%7C%20DM--Count%20%7C%20Nemotron--3.5-orange.svg)](#master-benchmark-results)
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
