"""
Generate publication-quality figures for the IEEE Capstone Paper from actual training logs and evaluation results.
Outputs PNGs (300 DPI) to reports/figures/ and paper/figures/.
"""

import json
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Configure matplotlib for clean IEEE publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"
OUT_FIG_DIR = ROOT / "reports" / "figures"
PAPER_FIG_DIR = ROOT.parent / "paper" / "figures"

OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, filename: str):
    p1 = OUT_FIG_DIR / filename
    p2 = PAPER_FIG_DIR / filename
    fig.savefig(p1, bbox_inches="tight", dpi=300)
    fig.savefig(p2, bbox_inches="tight", dpi=300)
    print(f"Saved: {p1} & {p2}")


def plot_pretrain_loss():
    df_500k = pd.read_csv(LOGS_DIR / "pretrain_M0_500k" / "metrics.txt")
    df_math = pd.read_csv(LOGS_DIR / "pretrain_math" / "metrics.csv")
    df_90m = pd.read_csv(LOGS_DIR / "pretrain_90m" / "metrics.txt")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))

    ax.plot(
        df_500k["tokens_processed"] / 1e6,
        df_500k["val_loss"],
        marker="o",
        markersize=3.5,
        linewidth=1.8,
        color="#1f77b4",
        label="13.77M TinyStories 500k (Val Loss: 1.7602)",
    )
    ax.plot(
        df_math["tokens_processed"] / 1e6,
        df_math["val_loss"],
        marker="s",
        markersize=4,
        linewidth=1.8,
        color="#ff7f0e",
        label="13.77M Continued Math (Val Loss: 1.9450)",
    )
    ax.plot(
        df_90m["tokens_processed"] / 1e6,
        df_90m["val_loss"],
        marker="^",
        markersize=4.5,
        linewidth=2.2,
        color="#2ca02c",
        label="89.8M Joint Curriculum (Val Loss: 1.3381)",
    )

    # Annotate final 90M point
    last_90m_tok = df_90m["tokens_processed"].iloc[-1] / 1e6
    last_90m_loss = df_90m["val_loss"].iloc[-1]
    ax.annotate(
        f"90M Final\n({last_90m_tok:.2f}M tok, Loss={last_90m_loss:.4f})",
        xy=(last_90m_tok, last_90m_loss),
        xytext=(last_90m_tok - 48, last_90m_loss + 0.32),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        color="#1b6b1b",
    )

    ax.set_title("Pre-training Validation Loss Curves (13.77M vs. 89.8M)")
    ax.set_xlabel("Tokens Processed (Millions)")
    ax.set_ylabel("Validation Cross-Entropy Loss")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    save_fig(fig, "pretrain_loss_curves.png")
    plt.close(fig)


def plot_sft_curves():
    df_ao = pd.read_csv(LOGS_DIR / "sft_ao_m0_math" / "metrics.csv")
    df_cot_500k = pd.read_csv(LOGS_DIR / "sft_cot_m0_500k" / "metrics.csv")
    df_cot_math = pd.read_csv(LOGS_DIR / "sft_cot_m0_math" / "metrics.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Subplot 1: Validation Loss
    ax1.plot(
        df_ao["step"],
        df_ao["val_loss"],
        marker="d",
        markersize=3.5,
        linewidth=1.6,
        color="#9467bd",
        label="M1 Answer-Only (Math Base)",
    )
    ax1.plot(
        df_cot_500k["step"],
        df_cot_500k["val_loss"],
        marker="o",
        markersize=3.5,
        linewidth=1.6,
        color="#1f77b4",
        label="M2 CoT (500k Base)",
    )
    ax1.plot(
        df_cot_math["step"],
        df_cot_math["val_loss"],
        marker="s",
        markersize=3.5,
        linewidth=1.8,
        color="#d62728",
        label="M2 CoT (Math Base)",
    )

    best_idx = df_cot_math["val_loss"].idxmin()
    best_step = df_cot_math.loc[best_idx, "step"]
    best_loss = df_cot_math.loc[best_idx, "val_loss"]
    ax1.scatter([best_step], [best_loss], color="#d62728", zorder=5, s=45)
    ax1.annotate(
        f"Best: {best_loss:.4f}\n(Step {best_step})",
        xy=(best_step, best_loss),
        xytext=(best_step - 350, best_loss + 0.25),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8,
        color="#a31515",
    )

    ax1.set_title("(a) SFT Validation Loss (13.77M)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Validation Loss")
    ax1.legend(loc="upper right", frameon=True)

    # Subplot 2: Format Compliance & Avg Reasoning Tokens (M2 CoT Math)
    color_fmt = "#2ca02c"
    color_tok = "#ff7f0e"
    l1 = ax2.plot(
        df_cot_math["step"],
        df_cot_math["val_format_validity"] * 100.0,
        marker="o",
        markersize=3.5,
        linewidth=1.8,
        color=color_fmt,
        label="Format Compliance (%)",
    )
    ax2.set_title("(b) Format Compliance & CoT Length (M2 Math)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Format Compliance (%)", color=color_fmt)
    ax2.tick_params(axis="y", labelcolor=color_fmt)
    ax2.set_ylim(0, 108)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(
        df_cot_math["step"],
        df_cot_math["val_avg_reasoning_tokens"],
        marker="^",
        markersize=3.5,
        linewidth=1.6,
        linestyle="--",
        color=color_tok,
        label="Avg <think> Tokens",
    )
    ax2_r.set_ylabel("Avg Reasoning Tokens", color=color_tok)
    ax2_r.tick_params(axis="y", labelcolor=color_tok)
    ax2_r.grid(False)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right", frameon=True)

    fig.tight_layout()
    save_fig(fig, "sft_training_curves.png")
    plt.close(fig)


def plot_tts_val500_comparison():
    df_13m = pd.read_csv(RESULTS_DIR / "m2_math_val" / "metrics.csv")
    with open(RESULTS_DIR / "tts_90m" / "tts_90m_results.json", "r", encoding="utf-8") as f:
        r_90m = json.load(f)

    # Extract 13.77M metrics (in %)
    greedy_13m = df_13m[(df_13m["strategy"] == "greedy") & (df_13m["match_mode"] == "strict")]["accuracy"].values[0] * 100
    pass1_13m = df_13m[(df_13m["strategy"] == "majority_voting") & (df_13m["k_or_n"] == 1) & (df_13m["match_mode"] == "strict")]["observed_pass_at_k"].values[0] * 100
    pass5_13m = df_13m[(df_13m["strategy"] == "majority_voting") & (df_13m["k_or_n"] == 5) & (df_13m["match_mode"] == "strict")]["observed_pass_at_k"].values[0] * 100
    maj5_13m = df_13m[(df_13m["strategy"] == "majority_voting") & (df_13m["k_or_n"] == 5) & (df_13m["match_mode"] == "strict")]["accuracy"].values[0] * 100
    bon5_13m = df_13m[(df_13m["strategy"] == "best_of_n_combined") & (df_13m["k_or_n"] == 5)]["accuracy"].values[0] * 100

    labels = [
        "Greedy\n(T=0.0)",
        "Pass@1\n(T=0.8)",
        "Majority@5\n(T=0.8)",
        "Best-of-5\n(T=0.8)",
        "Pass@5\n(Oracle)",
    ]
    vals_13m = [greedy_13m, pass1_13m, maj5_13m, bon5_13m, pass5_13m]
    vals_90m = [
        r_90m["greedy_exact_match"],
        r_90m["pass_at_1"],
        r_90m["majority_voting_k5"],
        r_90m["best_of_n_combined_n5"],
        r_90m["pass_at_5"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    b1 = ax.bar(x - width / 2, vals_13m, width, label="13.77M Math Baseline", color="#5b9bd5", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + width / 2, vals_90m, width, label="89.8M Scale-up", color="#ed7d31", edgecolor="black", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax.set_title("GSM8K Validation (500 Samples): 13.77M vs. 89.8M")
    ax.set_ylabel("Exact Match Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(vals_13m + vals_90m) * 1.2)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    save_fig(fig, "tts_val500_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_pretrain_loss()
    plot_sft_curves()
    plot_tts_val500_comparison()
    print("All paper figures generated successfully!")
