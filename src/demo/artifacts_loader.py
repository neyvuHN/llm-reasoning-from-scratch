"""Artifact loaders and matplotlib chart builders for Tabs 3, 4, and 5."""

import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_training_curves(base_dir: Union[str, Path]) -> Tuple[Optional[plt.Figure], str]:
    """Load recorded Pre-train and SFT loss CSVs and render convergence plots."""
    root = Path(base_dir)
    pretrain_csv = root / "logs" / "pretrain_math" / "metrics.csv"
    sft_cot_math_csv = root / "logs" / "sft_cot_m0_math" / "metrics.csv"
    sft_cot_500k_csv = root / "logs" / "sft_cot_m0_500k" / "metrics.csv"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    notes: List[str] = []

    if pretrain_csv.is_file():
        df_pre = pd.read_csv(pretrain_csv)
        if "step" in df_pre.columns and "train_loss" in df_pre.columns:
            axes[0].plot(df_pre["step"], df_pre["train_loss"], marker="o", label="Train Loss")
        if "step" in df_pre.columns and "val_loss" in df_pre.columns:
            axes[0].plot(df_pre["step"], df_pre["val_loss"], marker="s", label="Val Loss")
        axes[0].set_title("Pre-training Loss (Math-Augmented)")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
    else:
        axes[0].set_title("Pre-training Loss (Missing CSV)")
        axes[0].text(0.5, 0.5, "logs/pretrain_math/metrics.csv not found", ha="center", va="center")
        notes.append(f"Missing: {pretrain_csv.name}")

    plotted_sft = False
    for label, path in [("SFT CoT (Math)", sft_cot_math_csv), ("SFT CoT (500k)", sft_cot_500k_csv)]:
        if path.is_file():
            df_sft = pd.read_csv(path)
            if "step" in df_sft.columns and "val_loss" in df_sft.columns:
                axes[1].plot(df_sft["step"], df_sft["val_loss"], marker="o", label=f"{label} Val")
                plotted_sft = True
            elif "step" in df_sft.columns and "train_loss" in df_sft.columns:
                axes[1].plot(df_sft["step"], df_sft["train_loss"], marker="o", label=f"{label} Train")
                plotted_sft = True
    if plotted_sft:
        axes[1].set_title("SFT Chain-of-Thought Convergence")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Loss")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
    else:
        axes[1].set_title("SFT CoT Loss (Missing CSV)")
        axes[1].text(0.5, 0.5, "No SFT metrics.csv found in logs/", ha="center", va="center")
        notes.append("Missing SFT CoT CSVs")

    fig.tight_layout()
    status = "Loaded training curves from logs/." if not notes else " | ".join(notes)
    return fig, status


def load_kv_benchmark(
    base_dir: Union[str, Path],
    scale_label: str = "13.77M Baseline",
) -> Tuple[Optional[plt.Figure], pd.DataFrame, str]:
    """Load KV-Cache benchmark CSV for 13.77M or 90M and build a 2x2 matplotlib grid."""
    root = Path(base_dir)
    if "90" in scale_label:
        csv_path = root / "results" / "kv_profiling_90m" / "kv_cache_benchmark.csv"
    else:
        csv_path = root / "results" / "kv_profilling_13m" / "kv_cache_benchmark.csv"

    if not csv_path.is_file():
        return None, pd.DataFrame(), f"Diagnostic: Benchmark CSV not found at {csv_path}"

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    metrics = [
        ("decode_throughput_mean", "Decode Throughput (tok/s)", axes[0, 0]),
        ("tpot_ms_mean", "TPOT (ms / token)", axes[0, 1]),
        ("ttft_ms_mean", "TTFT (ms)", axes[1, 0]),
        ("peak_vram_mb_mean", "Peak VRAM (MB)", axes[1, 1]),
    ]

    for col, title, ax in metrics:
        if col in df.columns and "cache_mode" in df.columns and "context_length" in df.columns:
            for mode, marker in [("ON", "o"), ("OFF", "s")]:
                sub = df[df["cache_mode"] == mode].sort_values("context_length")
                if not sub.empty:
                    ax.plot(sub["context_length"], sub[col], marker=marker, label=f"Cache {mode}")
        ax.set_title(title)
        ax.set_xlabel("Context Length (L)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(f"KV Cache Profiling — {scale_label}", fontsize=13)
    fig.tight_layout()

    display_cols = [
        c
        for c in [
            "context_length",
            "output_length",
            "cache_mode",
            "decode_throughput_mean",
            "tpot_ms_mean",
            "ttft_ms_mean",
            "peak_vram_mb_mean",
            "total_time_ms_mean",
        ]
        if c in df.columns
    ]
    return fig, df[display_cols] if display_cols else df, f"Loaded {len(df)} rows from {csv_path.name}"


def load_tts_scaling(
    base_dir: Union[str, Path],
) -> Tuple[List[Tuple[str, str]], pd.DataFrame, Optional[plt.Figure], str]:
    """Load Test-Time Scaling figures, temperature curve, and 90M/13M summary metrics."""
    root = Path(base_dir)
    figures_dir = root / "results" / "figures"
    gallery: List[Tuple[str, str]] = []
    if figures_dir.is_dir():
        for png in sorted(figures_dir.glob("*.png")):
            gallery.append((str(png), png.stem.replace("_", " ")))

    rows = []
    tts_90m_json = root / "results" / "tts_90m_test" / "tts_90m_results.json"
    if tts_90m_json.is_file():
        with open(tts_90m_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows.append(
            {
                "Benchmark": "90M GSM8K Test (500 samples)",
                "Greedy EM (%)": data.get("greedy_exact_match"),
                "Pass@1 (%)": data.get("pass_at_1"),
                "Pass@5 (%)": data.get("pass_at_5"),
                "Majority Voting K=5 (%)": data.get("majority_voting_k5"),
                "Best-of-N (N=5) (%)": data.get("best_of_n_combined_n5"),
            }
        )

    temp_csv = root / "results" / "phase7_90m" / "temperature_curve.csv"
    temp_fig: Optional[plt.Figure] = None
    if temp_csv.is_file():
        df_temp = pd.read_csv(temp_csv)
        temp_fig, ax = plt.subplots(figsize=(7, 4))
        if "temperature" in df_temp.columns and "pass_at_1_accuracy" in df_temp.columns:
            ax.plot(df_temp["temperature"], df_temp["pass_at_1_accuracy"], marker="o", linewidth=2)
        ax.set_title("Temperature Sensitivity Curve (90M)")
        ax.set_xlabel("Temperature (T)")
        ax.set_ylabel("Pass@1 Accuracy (%)")
        ax.grid(True, alpha=0.3)
        temp_fig.tight_layout()

    summary_df = pd.DataFrame(rows)
    status = (
        f"Loaded {len(gallery)} scaling figures and {len(summary_df)} summary benchmark rows."
        if gallery or not summary_df.empty
        else "Diagnostic: No Test-Time Scaling artifacts found in results/."
    )
    return gallery, summary_df, temp_fig, status

