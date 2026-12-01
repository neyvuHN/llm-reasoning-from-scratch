"""Artifact loaders and matplotlib chart builders for Tabs 3, 4, and 5."""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    HAS_TB = True
except ImportError:
    EventAccumulator = None
    HAS_TB = False


def _read_tb_scalars(log_dir: Path, tag_candidates: List[str]) -> Optional[Tuple[List[int], List[float]]]:
    """Read scalar series from TensorBoard event files in `log_dir`."""
    if not HAS_TB or not log_dir.is_dir():
        return None
    event_files = sorted(log_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return None
    try:
        ea = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
        ea.Reload()
        available = set(ea.Tags().get("scalars", []))
        for tag in tag_candidates:
            if tag in available:
                events = ea.Scalars(tag)
                if events:
                    return [e.step for e in events], [float(e.value) for e in events]
    except Exception:
        return None
    return None


def _read_run_series(
    root: Path,
    rel_dir: str,
    csv_cols: List[str],
    tb_tags: List[str],
) -> Optional[Tuple[List[int], List[float]]]:
    """Load (steps, values) from metrics.csv first, falling back to TensorBoard events."""
    run_dir = root / rel_dir
    csv_path = run_dir / "metrics.csv"
    if csv_path.is_file():
        try:
            df = pd.read_csv(csv_path)
            if "step" in df.columns:
                for col in csv_cols:
                    if col in df.columns:
                        sub = df[["step", col]].dropna()
                        if not sub.empty:
                            return sub["step"].astype(int).tolist(), sub[col].astype(float).tolist()
        except Exception:
            pass
    return _read_tb_scalars(run_dir, tb_tags)


def load_training_curves(
    base_dir: Union[str, Path],
) -> Tuple[Optional[plt.Figure], List[Tuple[str, str]], pd.DataFrame, str]:
    """
    Load ALL Pre-train and SFT training runs from logs/ (TensorBoard + CSV)
    plus official publication figures from reports/figures/.
    """
    root = Path(base_dir)
    pretrain_runs = [
        ("M0 200k (TinyStories)", "logs/pretrain_M0_200k"),
        ("M0 500k (TinyStories)", "logs/pretrain_M0_500k"),
        ("M0 Math (Orca-Math)", "logs/pretrain_math"),
        ("M0 90M (Joint Pretrain)", "logs/pretrain_90m"),
    ]
    sft_runs = [
        ("M1 AO 500k", "logs/sft_ao_m0_500k"),
        ("M1 AO Math", "logs/sft_ao_m0_math"),
        ("M2 CoT 500k", "logs/sft_cot_m0_500k"),
        ("M2 CoT Math", "logs/sft_cot_m0_math"),
        ("M2 CoT 90M", "logs/sft_90m_cot"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    summary_rows: List[Dict[str, object]] = []

    pre_count = 0
    for label, rel_dir in pretrain_runs:
        series = _read_run_series(
            root,
            rel_dir,
            csv_cols=["val_loss", "train_loss"],
            tb_tags=["Val/Loss", "val_loss", "Train/Loss"],
        )
        if series is not None:
            steps, vals = series
            axes[0].plot(steps, vals, marker=".", linewidth=1.8, label=label)
            pre_count += 1
            best_val = min(vals)
            summary_rows.append(
                {
                    "Run": label,
                    "Stage": "Pre-training",
                    "Last Step": steps[-1],
                    "Final Loss": round(vals[-1], 4),
                    "Best Loss": round(best_val, 4),
                    "Best PPL": round(math.exp(min(best_val, 20.0)), 2),
                }
            )
    axes[0].set_title("Pre-training Validation Loss (All Lineages)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    if pre_count:
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "No pre-training logs found", ha="center", va="center")

    sft_count = 0
    for label, rel_dir in sft_runs:
        series = _read_run_series(
            root,
            rel_dir,
            csv_cols=["val_loss", "train_loss"],
            tb_tags=["SFT/ValLoss", "Val/Loss", "val_loss", "SFT/TrainLoss"],
        )
        if series is not None:
            steps, vals = series
            axes[1].plot(steps, vals, marker=".", linewidth=1.8, label=label)
            sft_count += 1
            best_val = min(vals)
            summary_rows.append(
                {
                    "Run": label,
                    "Stage": "SFT",
                    "Last Step": steps[-1],
                    "Final Loss": round(vals[-1], 4),
                    "Best Loss": round(best_val, 4),
                    "Best PPL": round(math.exp(min(best_val, 20.0)), 2),
                }
            )
    axes[1].set_title("SFT Validation Loss (M1 AO & M2 CoT — 13.8M vs 90M)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    if sft_count:
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No SFT logs found", ha="center", va="center")

    fig.tight_layout()

    official_gallery: List[Tuple[str, str]] = []
    for rel_img, caption in [
        ("reports/figures/pretrain_loss_curves.png", "Official Pre-training Loss Curves"),
        ("reports/figures/sft_training_curves.png", "Official SFT Training Curves"),
        ("reports/figures/data_integrity_and_leakage_prevention.png", "Data Integrity & Anti-Leakage"),
    ]:
        p = root / rel_img
        if p.is_file():
            official_gallery.append((str(p), caption))

    summary_df = pd.DataFrame(summary_rows)
    status = (
        f"Loaded {pre_count} pre-training runs, {sft_count} SFT runs from logs/, "
        f"and {len(official_gallery)} official figures."
    )
    return fig, official_gallery, summary_df, status


def _format_kv_df(df: pd.DataFrame) -> pd.DataFrame:
    display_cols = [
        c
        for c in [
            "scale",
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
    return df[display_cols] if display_cols else df


def load_kv_benchmark(
    base_dir: Union[str, Path],
    scale_label: str = "13.77M (Math)",
) -> Tuple[Optional[plt.Figure], List[Tuple[str, str]], pd.DataFrame, str]:
    """
    Load KV-Cache benchmark CSVs and official PNGs for:
    - 13.77M (500k)
    - 13.77M (Math)
    - 90M Scale-up
    - 13.77M vs 90M Comparison
    """
    root = Path(base_dir)
    gallery: List[Tuple[str, str]] = []

    if "Comparison" in scale_label or "vs" in scale_label.lower():
        comp_png = root / "reports" / "figures" / "kv_cache_13m_vs_90m.png"
        if comp_png.is_file():
            gallery.append((str(comp_png), "13.77M vs 90M KV Cache Comparison"))
        frames = []
        for tag, rel in [
            ("13.77M Math", "results/kv_profilling_13m/kv_cache_benchmark.csv"),
            ("90M", "results/kv_profiling_90m/kv_cache_benchmark.csv"),
        ]:
            p = root / rel
            if p.is_file():
                d = pd.read_csv(p)
                d.insert(0, "scale", tag)
                frames.append(d)
        if not frames:
            return None, gallery, pd.DataFrame(), "Diagnostic: No comparison CSVs found."
        df = pd.concat(frames, ignore_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for tag, style in [("13.77M Math", "o-"), ("90M", "s-")]:
            sub_on = df[(df["scale"] == tag) & (df["cache_mode"] == "ON")].sort_values("context_length")
            if not sub_on.empty:
                axes[0].plot(sub_on["context_length"], sub_on["decode_throughput_mean"], style, label=f"{tag} (ON)")
                axes[1].plot(sub_on["context_length"], sub_on["tpot_ms_mean"], style, label=f"{tag} (ON)")
        axes[0].set_title("Decode Throughput (Cache ON): 13.77M vs 90M")
        axes[0].set_xlabel("Context Length (L)")
        axes[0].set_ylabel("tok/s")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].set_title("TPOT ms/token (Cache ON): 13.77M vs 90M")
        axes[1].set_xlabel("Context Length (L)")
        axes[1].set_ylabel("ms/token")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        return fig, gallery, _format_kv_df(df), f"Loaded comparison ({len(df)} rows) + {len(gallery)} figure(s)."

    if "90" in scale_label:
        csv_path = root / "results" / "kv_profiling_90m" / "kv_cache_benchmark.csv"
        png_dir = root / "reports" / "figures" / "kv_cache_90m"
    elif "500k" in scale_label:
        csv_path = root / "reports" / "m2_kv_cache_m0_500k" / "kv_cache_benchmark.csv"
        png_dir = root / "reports" / "m2_kv_cache_m0_500k"
    else:
        csv_path = root / "reports" / "m2_kv_cache_m0_math" / "kv_cache_benchmark.csv"
        if not csv_path.is_file():
            csv_path = root / "results" / "kv_profilling_13m" / "kv_cache_benchmark.csv"
        png_dir = root / "reports" / "m2_kv_cache_m0_math"

    if png_dir.is_dir():
        for png in sorted(png_dir.glob("*.png")):
            gallery.append((str(png), png.stem.replace("_", " ")))

    if not csv_path.is_file():
        return None, gallery, pd.DataFrame(), f"Diagnostic: Benchmark CSV not found at {csv_path}"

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
    return fig, gallery, _format_kv_df(df), f"Loaded {len(df)} rows from {csv_path.name} and {len(gallery)} official PNGs."


def _read_tts_txt(path: Path) -> Dict[Tuple[str, int, str], float]:
    """Parse metrics_t04.txt / metrics_t08.txt CSV into {(strategy, k, match_mode): pct}."""
    out: Dict[Tuple[str, int, str], float] = {}
    if not path.is_file():
        return out
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        key = (str(row["strategy"]), int(row["k_or_n"]), str(row["match_mode"]))
        out[key] = round(float(row["accuracy"]) * 100.0, 2)
        if pd.notna(row.get("observed_pass_at_k")):
            out[("pass_at_k", int(row["k_or_n"]), str(row["match_mode"]))] = round(
                float(row["observed_pass_at_k"]) * 100.0, 2
            )
    return out


def load_tts_scaling(
    base_dir: Union[str, Path],
) -> Tuple[List[Tuple[str, str]], pd.DataFrame, pd.DataFrame, Optional[plt.Figure], str]:
    """
    Load ALL Test-Time Scaling figures (reports/figures + results/figures),
    Side-by-Side 13.77M Math vs 90M tables, verifier ablation table, and temperature curve.
    """
    root = Path(base_dir)
    gallery: List[Tuple[str, str]] = []
    candidate_figs = [
        ("reports/figures/phase7_tts_scaling_and_verifier.png", "Phase 7: TTS Scaling & Verifier (90M)"),
        ("reports/figures/phase7_temperature_curve.png", "Phase 7: Temperature Sensitivity Curve (90M)"),
        ("reports/figures/phase7_reasoning_length.png", "Phase 7: Reasoning Length Analysis (90M)"),
        ("reports/figures/tts_val500_comparison.png", "13.77M Val-500 TTS Comparison (500k vs Math)"),
        ("results/figures/tts_scaling_m2_math_test.png", "13.77M M2 Math Test Scaling"),
        ("results/figures/tts_scaling_m2_math_val.png", "13.77M M2 Math Val Scaling"),
        ("results/figures/tts_scaling_m2_500k_val.png", "13.77M M2 500k Val Scaling"),
    ]
    for rel_img, caption in candidate_figs:
        p = root / rel_img
        if p.is_file():
            gallery.append((str(p), caption))

    summary_rows: List[Dict[str, object]] = []
    verifier_rows: List[Dict[str, object]] = []

    m13_t04 = _read_tts_txt(root / "results" / "tts_math_test" / "metrics_t04.txt")
    m13_t08 = _read_tts_txt(root / "results" / "tts_math_test" / "metrics_t08.txt")

    p7_json = root / "results" / "phase7_90m" / "phase7_summary_metrics.json"
    if p7_json.is_file():
        with open(p7_json, "r", encoding="utf-8") as f:
            p7 = json.load(f)
        t04 = p7["test_time_scaling_optimal_t04"]
        t08 = p7["test_time_scaling_baseline_t08"]
        summary_rows.extend(
            [
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Greedy (T=0.0)",
                    "13.77M Math (%)": round(p7["baseline_13m"]["greedy_acc"], 2),
                    "90M Scale-up (%)": round(p7["model_90m"]["greedy_acc"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Pass@1 (T=0.4)",
                    "13.77M Math (%)": m13_t04.get(("pass_at_k", 1, "flexible")),
                    "90M Scale-up (%)": round(t04["pass_at_1"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Majority Voting K=5 (T=0.4)",
                    "13.77M Math (%)": m13_t04.get(("majority_voting", 5, "flexible")),
                    "90M Scale-up (%)": round(t04["voting_k5"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Best-of-N Combined N=5 (T=0.4)",
                    "13.77M Math (%)": m13_t04.get(("best_of_n_combined", 5, "flexible")),
                    "90M Scale-up (%)": round(t04["bon_combined_n5"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Pass@5 Upper Bound (T=0.4)",
                    "13.77M Math (%)": m13_t04.get(("pass_at_k", 5, "flexible")),
                    "90M Scale-up (%)": round(t04["pass_at_5"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Majority Voting K=5 (T=0.8)",
                    "13.77M Math (%)": m13_t08.get(("majority_voting", 5, "flexible")),
                    "90M Scale-up (%)": round(t08["voting_k5"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Best-of-N Combined N=5 (T=0.8)",
                    "13.77M Math (%)": m13_t08.get(("best_of_n_combined", 5, "flexible")),
                    "90M Scale-up (%)": round(t08["bon_combined_n5"], 2),
                },
                {
                    "Chiến lược (GSM8K Test, N=1,319)": "Pass@5 Upper Bound (T=0.8)",
                    "13.77M Math (%)": m13_t08.get(("pass_at_k", 5, "flexible")),
                    "90M Scale-up (%)": round(t08["pass_at_5"], 2),
                },
            ]
        )
        ver = p7.get("verifier_ablation_t04_n5", {})
        verifier_rows.extend(
            [
                {
                    "Verifier Tier (N=5)": "Format Only",
                    "13.77M Math (T=0.4) %": m13_t04.get(("best_of_n_format", 5, "flexible")),
                    "13.77M Math (T=0.8) %": m13_t08.get(("best_of_n_format", 5, "flexible")),
                    "90M (T=0.4) %": round(float(ver.get("format_only", 0.0)), 2),
                    "90M (T=0.8) %": None,
                },
                {
                    "Verifier Tier (N=5)": "Arithmetic Only",
                    "13.77M Math (T=0.4) %": m13_t04.get(("best_of_n_arithmetic", 5, "flexible")),
                    "13.77M Math (T=0.8) %": m13_t08.get(("best_of_n_arithmetic", 5, "flexible")),
                    "90M (T=0.4) %": round(float(ver.get("arithmetic_only", 0.0)), 2),
                    "90M (T=0.8) %": None,
                },
                {
                    "Verifier Tier (N=5)": "Consistency (Voting)",
                    "13.77M Math (T=0.4) %": m13_t04.get(("majority_voting", 5, "flexible")),
                    "13.77M Math (T=0.8) %": m13_t08.get(("majority_voting", 5, "flexible")),
                    "90M (T=0.4) %": round(float(ver.get("consistency_only", 0.0)), 2),
                    "90M (T=0.8) %": round(float(t08.get("voting_k5", 0.0)), 2),
                },
                {
                    "Verifier Tier (N=5)": "Combined Verifier",
                    "13.77M Math (T=0.4) %": m13_t04.get(("best_of_n_combined", 5, "flexible")),
                    "13.77M Math (T=0.8) %": m13_t08.get(("best_of_n_combined", 5, "flexible")),
                    "90M (T=0.4) %": round(float(ver.get("combined", 0.0)), 2),
                    "90M (T=0.8) %": round(float(t08.get("bon_combined_n5", 0.0)), 2),
                },
            ]
        )

    temp_csv = root / "results" / "phase7_90m" / "temperature_curve.csv"
    temp_fig: Optional[plt.Figure] = None
    if temp_csv.is_file():
        df_temp = pd.read_csv(temp_csv)
        temp_fig, ax = plt.subplots(figsize=(7, 4))
        if "temperature" in df_temp.columns and "pass_at_1_accuracy" in df_temp.columns:
            ax.plot(df_temp["temperature"], df_temp["pass_at_1_accuracy"], marker="o", linewidth=2, label="90M Pass@1")
        ax.set_title("Temperature Sensitivity Curve (90M, GSM8K Test)")
        ax.set_xlabel("Temperature (T)")
        ax.set_ylabel("Pass@1 Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        temp_fig.tight_layout()

    summary_df = pd.DataFrame(summary_rows)
    verifier_df = pd.DataFrame(verifier_rows)
    status = (
        f"Loaded {len(gallery)} scaling figures, {len(summary_df)} side-by-side comparison rows, "
        f"and {len(verifier_df)} verifier ablation rows."
        if gallery or not summary_df.empty
        else "Diagnostic: No Test-Time Scaling artifacts found in results/ or reports/."
    )
    return gallery, summary_df, verifier_df, temp_fig, status
