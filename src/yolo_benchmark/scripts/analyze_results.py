#!/usr/bin/env python3
"""
analyze_results.py

Reads benchmark CSVs, generates a comparison table and latency chart.
Excludes backends with 0 rows (e.g. failed INT8 run).

Author: Subramanian
"""

import glob
import os
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = "/root/subramanian_ws/src/yolo_benchmark/results"
OUTPUT_DIR  = "/root/subramanian_ws/src/yolo_benchmark/results"

# Model sizes in MB (from export step)
MODEL_SIZES = {
    "yolov8n_pt":        6.25,
    "yolov8s_pt":       21.50,
    "yolov8m_pt":       52.00,
    "yolov8n_onnx_fp32": 12.26,
    "yolov8n_onnx_int8":  3.34,  # size-only, no inference data
}

LABELS = {
    "yolov8n_pt":        "YOLOv8n\n(PyTorch)",
    "yolov8s_pt":        "YOLOv8s\n(PyTorch)",
    "yolov8m_pt":        "YOLOv8m\n(PyTorch)",
    "yolov8n_onnx_fp32": "YOLOv8n\n(ONNX FP32)",
    "yolov8n_onnx_int8": "YOLOv8n\n(ONNX INT8)*",
}

COLORS = {
    "yolov8n_pt":        "#4C72B0",
    "yolov8s_pt":        "#55A868",
    "yolov8m_pt":        "#C44E52",
    "yolov8n_onnx_fp32": "#8172B2",
    "yolov8n_onnx_int8": "#CCB974",
}


def load_csvs():
    rows = []
    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "yolov8*.csv"))):
        key = Path(f).stem
        if key == "smoke_test":
            continue
        df = pd.read_csv(f)
        if len(df) == 0:
            print(f"  [skip] {key} — no data rows (inference failed)")
            continue
        rows.append({
            "key":        key,
            "label":      LABELS.get(key, key),
            "n_frames":   len(df),
            "median_lat": df["latency_ms"].median(),
            "mean_lat":   df["latency_ms"].mean(),
            "std_lat":    df["latency_ms"].std(),
            "p95_lat":    df["latency_ms"].quantile(0.95),
            "mean_det":   df["num_detections"].mean(),
            "mean_conf":  df["mean_conf"].mean(),
            "peak_rss":   df["peak_rss_mb"].max(),
            "model_mb":   MODEL_SIZES.get(key, float("nan")),
        })
    return pd.DataFrame(rows)


def print_table(summary):
    print("\n" + "="*85)
    print("  YOLOv8 Backend Benchmark — KITTI Driving Dataset (100 frames each)")
    print("="*85)
    print(f"  {'Backend':<22} {'Median(ms)':>10} {'Mean(ms)':>10} {'P95(ms)':>9} "
          f"{'Detections':>11} {'Conf':>6} {'ModelMB':>9}")
    print("-"*85)
    for _, r in summary.iterrows():
        print(f"  {r['key']:<22} {r['median_lat']:>10.1f} {r['mean_lat']:>10.1f} "
              f"{r['p95_lat']:>9.1f} {r['mean_det']:>11.1f} "
              f"{r['mean_conf']:>6.3f} {r['model_mb']:>9.2f}")
    print("="*85)
    print("  * INT8 inference not available: ConvInteger op unsupported in")
    print("    ONNX Runtime 1.16.3 on x86 emulation. Size reported only.")
    print("="*85 + "\n")


def plot_latency(summary):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "YOLOv8 Backend Benchmark on KITTI Driving Data\n"
        "Platform: ROS Noetic · x86 emulation (Apple Silicon) · CPU inference",
        fontsize=11, y=1.01
    )

    keys   = summary["key"].tolist()
    labels = [LABELS.get(k, k) for k in keys]
    colors = [COLORS.get(k, "#999999") for k in keys]
    x      = np.arange(len(keys))

    # --- Left: latency bar chart with error bars ---
    ax = axes[0]
    bars = ax.bar(x, summary["median_lat"], yerr=summary["std_lat"],
                  color=colors, capsize=5, width=0.55, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Inference Latency (ms)", fontsize=10)
    ax.set_title("Median Latency ± Std Dev", fontsize=10)
    ax.set_ylim(0, summary["median_lat"].max() * 1.3)
    ax.axhline(1000, color="green", linestyle="--", linewidth=0.8, label="1000ms target")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Annotate bars with values
    for bar, val in zip(bars, summary["median_lat"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                f"{val:.0f}ms", ha="center", va="bottom", fontsize=8)

    # --- Right: model size vs latency scatter ---
    ax2 = axes[1]
    for _, r in summary.iterrows():
        ax2.scatter(r["model_mb"], r["median_lat"],
                    color=COLORS.get(r["key"], "#999"),
                    s=120, zorder=3, edgecolors="white", linewidth=0.8)
        ax2.annotate(LABELS.get(r["key"], r["key"]).replace("\n", " "),
                     (r["model_mb"], r["median_lat"]),
                     textcoords="offset points", xytext=(6, 4), fontsize=7.5)

    # Add INT8 size-only point (no latency)
    int8_mb = MODEL_SIZES["yolov8n_onnx_int8"]
    ax2.axvline(int8_mb, color=COLORS["yolov8n_onnx_int8"],
                linestyle=":", linewidth=1.2)
    ax2.text(int8_mb + 0.3, summary["median_lat"].max() * 0.95,
             f"INT8*\n{int8_mb:.1f}MB\n(no inference)", fontsize=7,
             color=COLORS["yolov8n_onnx_int8"])

    ax2.set_xlabel("Model Size (MB)", fontsize=10)
    ax2.set_ylabel("Median Latency (ms)", fontsize=10)
    ax2.set_title("Model Size vs. Latency Trade-off", fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "benchmark_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[analyze] Chart saved: {out_path}")
    return out_path


def main():
    print("[analyze] Loading CSVs...")
    summary = load_csvs()
    print(f"[analyze] {len(summary)} backends with valid data")

    print_table(summary)

    # Save summary table as CSV
    table_path = os.path.join(OUTPUT_DIR, "benchmark_summary.csv")
    summary.to_csv(table_path, index=False, float_format="%.2f")
    print(f"[analyze] Summary CSV saved: {table_path}")

    plot_latency(summary)
    print("[analyze] Done.")


if __name__ == "__main__":
    main()