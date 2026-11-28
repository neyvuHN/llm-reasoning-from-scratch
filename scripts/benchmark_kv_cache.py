"""
Benchmark Protocol for KV Cache Profiling (Milestone 2 Requirement).
Evaluates Cache ON vs Cache OFF across context lengths {128, 512, 1024, 2048}.
Measures:
- Throughput (generated tokens/sec, both Decode and End-to-End)
- Time To First Token (TTFT, ms)
- Next token latency / Time Per Output Token (TPOT, ms/token)
- Prefill Latency (ms)
- Peak GPU VRAM allocated & reserved (MB)
- Theoretical KV Cache footprint (MB)

Outputs:
- Raw metrics: results/kv_cache_benchmark.csv & results/kv_cache_benchmark.json
- Figures: reports/figures/kv_cache_throughput.png, tpot.png, vram.png, ttft.png, speedup.png
- Comprehensive Dynamic Markdown Report: reports/m2_kv_cache_profiling_report.md
"""

import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import json
import platform
import time
from typing import Dict, List, Any, Optional
import numpy as np
import torch

try:
    import yaml
except ImportError:
    yaml = None

from src.model.transformer import TransformerLM
from src.inference.engine import InferenceEngine, GenerationConfig, verify_cache_equivalence


def get_environment_info(device: torch.device) -> Dict[str, Any]:
    """Collects hardware and software execution environment details."""
    env = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        env["gpu_name"] = torch.cuda.get_device_name(device)
        env["gpu_capability"] = torch.cuda.get_device_capability(device)
        env["total_vram_gb"] = round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
    return env


def benchmark_single_run(
    engine: InferenceEngine,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool,
    device: torch.device,
) -> Dict[str, float]:
    """
    Executes a single generation run with strict GPU synchronization and peak VRAM tracking.
    Note: Does NOT call torch.cuda.empty_cache() inside repeat loops to avoid allocator thrashing
    and syscall latency noise; resets peak memory stats instead.
    """
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        use_cache=use_cache,
        do_sample=False,  # Greedy decoding for consistent, deterministic latency
        temperature=0.0,
        stop_token_ids=[],  # Ensure benchmark generates exact target output length
    )

    result = engine.generate(prompt_ids, config=config)

    # Validate that full token budget was generated
    if result.num_generated_tokens != max_new_tokens:
        raise RuntimeError(
            f"Benchmark run generated {result.num_generated_tokens} tokens, expected {max_new_tokens}!"
        )

    if is_cuda:
        torch.cuda.synchronize(device)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    else:
        peak_vram_mb = 0.0
        peak_reserved_mb = 0.0

    return {
        "ttft_ms": result.ttft_s * 1000.0,
        "prefill_ms": result.prefill_latency_s * 1000.0,
        "decode_ms": result.decode_latency_s * 1000.0,
        "total_ms": result.total_latency_s * 1000.0,
        "tpot_ms": result.tpot_s * 1000.0,
        "throughput_tok_s": result.throughput_tokens_per_s,
        "decode_throughput_tok_s": result.decode_throughput_tokens_per_s,
        "peak_vram_mb": peak_vram_mb,
        "peak_reserved_mb": peak_reserved_mb,
        "tokens_generated": result.num_generated_tokens,
    }


def run_benchmark_protocol(
    model: TransformerLM,
    context_lengths: List[int],
    output_len: int,
    num_repeats: int = 5,
    num_warmups: int = 2,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """
    Runs the full benchmark matrix: context_lengths x {Cache ON, Cache OFF}.
    Interleaves ON/OFF execution across repeats to balance thermal and clock conditions.
    """
    if device is None:
        device = next(model.parameters()).device

    engine = InferenceEngine(model, tokenizer=None, device=device)
    results = []

    print(f"\n{'='*75}")
    print(f"BENCHMARK PROTOCOL: Contexts {context_lengths} | Output {output_len} tokens")
    print(f"Device: {device} | Repeats: {num_repeats} | Warmups: {num_warmups}")
    print(f"{'='*75}\n")

    # Fixed seed for deterministic dummy prompt generation
    torch.manual_seed(42)

    for ctx_len in context_lengths:
        # Pre-clean memory before starting a new context length test
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

        # Generate dummy input prompt of length ctx_len (avoid special tokens 0..7)
        prompt_ids = torch.randint(8, model.vocab_size, (1, ctx_len), device=device)

        # Theoretical KV Cache footprint: 2 * B * L * H * T * D_h * sizeof(dtype)
        # Note: Factor 2 accounts for storing both Key and Value tensors
        # Total cached positions during decoding is ctx_len + output_len - 1
        total_T = max(ctx_len + output_len - 1, 1)
        dtype_size = next(model.parameters()).element_size()
        theo_kv_cache_bytes = 2 * 1 * model.n_layers * model.n_heads * total_T * model.head_dim * dtype_size
        theo_kv_cache_mb = theo_kv_cache_bytes / (1024.0 * 1024.0)

        # Warm-up runs outside the timed loop for both modes
        for use_cache in [True, False]:
            for _ in range(num_warmups):
                _ = benchmark_single_run(
                    engine, prompt_ids, max_new_tokens=output_len, use_cache=use_cache, device=device
                )

        runs_on: List[Dict[str, float]] = []
        runs_off: List[Dict[str, float]] = []

        # Interleaved repeat runs to eliminate systematic thermal/frequency bias
        for rep in range(num_repeats):
            modes = [True, False] if (rep % 2 == 0) else [False, True]
            for use_cache in modes:
                m = benchmark_single_run(
                    engine, prompt_ids, max_new_tokens=output_len, use_cache=use_cache, device=device
                )
                if use_cache:
                    runs_on.append(m)
                else:
                    runs_off.append(m)

        for use_cache, runs in [(True, runs_on), (False, runs_off)]:
            cache_mode = "ON" if use_cache else "OFF"
            agg = {
                "context_length": ctx_len,
                "output_length": output_len,
                "use_cache": use_cache,
                "cache_mode": cache_mode,
                "theoretical_kv_cache_mb": round(theo_kv_cache_mb if use_cache else 0.0, 3),
                "ttft_ms_mean": float(np.mean([r["ttft_ms"] for r in runs])),
                "ttft_ms_median": float(np.median([r["ttft_ms"] for r in runs])),
                "ttft_ms_std": float(np.std([r["ttft_ms"] for r in runs])),
                "prefill_ms_mean": float(np.mean([r["prefill_ms"] for r in runs])),
                "prefill_ms_median": float(np.median([r["prefill_ms"] for r in runs])),
                "prefill_ms_std": float(np.std([r["prefill_ms"] for r in runs])),
                "tpot_ms_mean": float(np.mean([r["tpot_ms"] for r in runs])),
                "tpot_ms_median": float(np.median([r["tpot_ms"] for r in runs])),
                "tpot_ms_std": float(np.std([r["tpot_ms"] for r in runs])),
                "throughput_mean": float(np.mean([r["throughput_tok_s"] for r in runs])),
                "throughput_median": float(np.median([r["throughput_tok_s"] for r in runs])),
                "throughput_std": float(np.std([r["throughput_tok_s"] for r in runs])),
                "decode_throughput_mean": float(np.mean([r["decode_throughput_tok_s"] for r in runs])),
                "decode_throughput_median": float(np.median([r["decode_throughput_tok_s"] for r in runs])),
                "decode_throughput_std": float(np.std([r["decode_throughput_tok_s"] for r in runs])),
                "peak_vram_mb_mean": float(np.mean([r["peak_vram_mb"] for r in runs])),
                "peak_vram_mb_median": float(np.median([r["peak_vram_mb"] for r in runs])),
                "peak_vram_mb_std": float(np.std([r["peak_vram_mb"] for r in runs])),
                "peak_reserved_mb_mean": float(np.mean([r["peak_reserved_mb"] for r in runs])),
                "total_time_ms_mean": float(np.mean([r["total_ms"] for r in runs])),
                "runs_raw": runs,
            }
            results.append(agg)

            print(
                f"Context = {ctx_len:<4} | Cache = {cache_mode:<3} | "
                f"Throughput: {agg['throughput_mean']:>6.1f} tok/s | "
                f"TPOT: {agg['tpot_ms_mean']:>5.2f} ms | "
                f"TTFT: {agg['ttft_ms_mean']:>5.2f} ms | "
                f"Peak VRAM: {agg['peak_vram_mb_mean']:>6.1f} MB"
            )

    return results


def export_metrics_and_figures(
    results: List[Dict[str, Any]],
    env_info: Dict[str, Any],
    results_dir: str = "results",
    reports_dir: str = "reports",
    numerical_result: Optional[Dict[str, Any]] = None,
) -> None:
    """Exports raw CSV/JSON, generated plots with error bars, and a dynamic Markdown report."""
    os.makedirs(results_dir, exist_ok=True)
    figures_dir = os.path.join(reports_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Export JSON
    json_path = os.path.join(results_dir, "kv_cache_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"environment": env_info, "benchmark_results": results}, f, indent=2)
    print(f"[+] Saved raw JSON to: {json_path}")

    # 2. Export CSV
    csv_path = os.path.join(results_dir, "kv_cache_benchmark.csv")
    import csv
    fieldnames = [
        "context_length", "output_length", "cache_mode", "use_cache",
        "throughput_mean", "throughput_median", "throughput_std",
        "decode_throughput_mean", "decode_throughput_median", "decode_throughput_std",
        "tpot_ms_mean", "tpot_ms_median", "tpot_ms_std",
        "ttft_ms_mean", "ttft_ms_median", "ttft_ms_std",
        "prefill_ms_mean", "prefill_ms_median", "prefill_ms_std",
        "peak_vram_mb_mean", "peak_vram_mb_median", "peak_vram_mb_std",
        "peak_reserved_mb_mean",
        "theoretical_kv_cache_mb",
        "total_time_ms_mean",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: round(r[k], 3) if isinstance(r.get(k), float) else r.get(k) for k in fieldnames}
            writer.writerow(row)
    print(f"[+] Saved raw CSV to: {csv_path}")

    ctx_lengths = sorted(list(set(r["context_length"] for r in results)))
    on_data = {r["context_length"]: r for r in results if r["use_cache"]}
    off_data = {r["context_length"]: r for r in results if not r["use_cache"]}

    # 3. Generate Charts (Matplotlib) with Error Bars & Speedup
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot 1: Throughput (tokens/sec) vs Context Length
        plt.figure(figsize=(8, 5))
        plt.errorbar(
            ctx_lengths,
            [on_data[c]["throughput_mean"] for c in ctx_lengths],
            yerr=[on_data[c]["throughput_std"] for c in ctx_lengths],
            fmt="o-", label="KV Cache ON", color="#1f77b4", linewidth=2.5, markersize=7, capsize=4
        )
        plt.errorbar(
            ctx_lengths,
            [off_data[c]["throughput_mean"] for c in ctx_lengths],
            yerr=[off_data[c]["throughput_std"] for c in ctx_lengths],
            fmt="s--", label="KV Cache OFF", color="#d62728", linewidth=2, markersize=7, capsize=4
        )
        plt.title("Inference Throughput vs Context Length", fontsize=13, fontweight="bold")
        plt.xlabel("Context Length (Tokens)", fontsize=11)
        plt.ylabel("Throughput (Tokens / Second)", fontsize=11)
        plt.xticks(ctx_lengths)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "kv_cache_throughput.png"), dpi=200)
        plt.close()

        # Plot 2: TPOT (ms/token) vs Context Length
        plt.figure(figsize=(8, 5))
        plt.errorbar(
            ctx_lengths,
            [on_data[c]["tpot_ms_mean"] for c in ctx_lengths],
            yerr=[on_data[c]["tpot_ms_std"] for c in ctx_lengths],
            fmt="o-", label="KV Cache ON", color="#2ca02c", linewidth=2.5, markersize=7, capsize=4
        )
        plt.errorbar(
            ctx_lengths,
            [off_data[c]["tpot_ms_mean"] for c in ctx_lengths],
            yerr=[off_data[c]["tpot_ms_std"] for c in ctx_lengths],
            fmt="s--", label="KV Cache OFF", color="#d62728", linewidth=2, markersize=7, capsize=4
        )
        plt.title("Next Token Latency (TPOT) vs Context Length", fontsize=13, fontweight="bold")
        plt.xlabel("Context Length (Tokens)", fontsize=11)
        plt.ylabel("Time Per Output Token (ms)", fontsize=11)
        plt.xticks(ctx_lengths)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "kv_cache_tpot.png"), dpi=200)
        plt.close()

        # Plot 3: TTFT (ms) vs Context Length (Promised in specification)
        plt.figure(figsize=(8, 5))
        plt.errorbar(
            ctx_lengths,
            [on_data[c]["ttft_ms_mean"] for c in ctx_lengths],
            yerr=[on_data[c]["ttft_ms_std"] for c in ctx_lengths],
            fmt="o-", label="KV Cache ON (Prefill)", color="#17becf", linewidth=2.5, markersize=7, capsize=4
        )
        plt.errorbar(
            ctx_lengths,
            [off_data[c]["ttft_ms_mean"] for c in ctx_lengths],
            yerr=[off_data[c]["ttft_ms_std"] for c in ctx_lengths],
            fmt="s--", label="KV Cache OFF (Prefill)", color="#e377c2", linewidth=2, markersize=7, capsize=4
        )
        plt.title("Time To First Token (TTFT) vs Context Length", fontsize=13, fontweight="bold")
        plt.xlabel("Context Length (Tokens)", fontsize=11)
        plt.ylabel("TTFT (ms)", fontsize=11)
        plt.xticks(ctx_lengths)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "kv_cache_ttft.png"), dpi=200)
        plt.close()

        # Plot 4: Peak VRAM (MB) vs Context Length
        plt.figure(figsize=(8, 5))
        plt.plot(ctx_lengths, [on_data[c]["peak_vram_mb_mean"] for c in ctx_lengths], "o-", label="Peak VRAM (Cache ON)", color="#9467bd", linewidth=2.5, markersize=7)
        plt.plot(ctx_lengths, [off_data[c]["peak_vram_mb_mean"] for c in ctx_lengths], "s--", label="Peak VRAM (Cache OFF)", color="#ff7f0e", linewidth=2, markersize=7)
        if any(on_data[c]["theoretical_kv_cache_mb"] > 0 for c in ctx_lengths):
            plt.plot(ctx_lengths, [on_data[c]["theoretical_kv_cache_mb"] for c in ctx_lengths], "^:", label="Theo. KV Cache Memory", color="#7f7f7f", linewidth=1.8, markersize=6)
        plt.title("Peak GPU VRAM Usage vs Context Length", fontsize=13, fontweight="bold")
        plt.xlabel("Context Length (Tokens)", fontsize=11)
        plt.ylabel("Peak VRAM Allocated (MB)", fontsize=11)
        plt.xticks(ctx_lengths)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "kv_cache_vram.png"), dpi=200)
        plt.close()

        # Plot 5: Speedup Factor (Cache ON vs Cache OFF)
        speedups = [
            off_data[c]["tpot_ms_mean"] / max(on_data[c]["tpot_ms_mean"], 1e-6)
            for c in ctx_lengths
        ]
        plt.figure(figsize=(8, 5))
        plt.plot(ctx_lengths, speedups, "D-", color="#d62728", linewidth=2.5, markersize=8)
        for c, s in zip(ctx_lengths, speedups):
            plt.annotate(f"{s:.2f}x", (c, s), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold")
        plt.title("Decode Speedup Factor (Cache ON vs Cache OFF)", fontsize=13, fontweight="bold")
        plt.xlabel("Context Length (Tokens)", fontsize=11)
        plt.ylabel("Speedup Ratio (x)", fontsize=11)
        plt.xticks(ctx_lengths)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "kv_cache_speedup.png"), dpi=200)
        plt.close()

        print(f"[+] Saved 5 profiling plots to: {figures_dir}")
    except Exception as e:
        print(f"[!] Warning: Could not generate matplotlib charts: {e}")

    # 4. Generate Comprehensive Dynamic Markdown Report
    output_len_val = results[0]["output_length"] if results else 64
    max_speedup = 0.0
    max_speedup_ctx = None
    for c in ctx_lengths:
        if c in on_data and c in off_data and on_data[c]["tpot_ms_mean"] > 0:
            sp = off_data[c]["tpot_ms_mean"] / on_data[c]["tpot_ms_mean"]
            if sp > max_speedup:
                max_speedup = sp
                max_speedup_ctx = c

    max_vram_measured = max((r["peak_vram_mb"] for res in results for r in res.get("runs_raw", [])), default=0.0)

    cfg = env_info.get("model_config", {})
    total_params = env_info.get("total_parameters", 13767552)
    non_emb_params = env_info.get("non_embedding_parameters", 10621824)

    report_path = os.path.join(reports_dir, "m2_kv_cache_profiling_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Báo Cáo Nghiên Cứu Định Lượng: Autoregressive Inference & KV Cache Profiling (Milestone 2)\n\n")
        f.write("> **Đề tài:** Xây dựng, Tối ưu và Căn chỉnh Mô hình Ngôn ngữ Lớn từ số 0 (Hướng C — Reasoning & Test-Time Compute)\n")
        f.write(f"> **Môi trường thực thi:** {env_info.get('device', 'CPU')} | OS: {env_info.get('os')} | PyTorch: {env_info.get('pytorch_version')}\n")
        if "gpu_name" in env_info:
            f.write(f"> **GPU Phần cứng:** {env_info['gpu_name']} ({env_info.get('total_vram_gb', 'N/A')} GB VRAM)\n")
        f.write(f"> **Checkpoint sử dụng:** `{env_info.get('checkpoint', 'N/A')}` (Chế độ: {'Đánh giá chính thức M0' if env_info.get('evaluation_mode') else 'Kiểm thử kiến trúc / DEBUG'})\n")
        f.write("\n---\n\n")

        f.write("## 1. Phương Pháp Luận Thực Nghiệm (Benchmark Protocol)\n\n")
        f.write(
            f"- **Kiến trúc mô hình:** Llama-style Decoder-Only Transformer "
            f"({total_params:,} tham số, Non-embedding: {non_emb_params:,}, "
            f"`d_model={cfg.get('d_model', 384)}`, `n_layers={cfg.get('n_layers', 6)}`, "
            f"`n_heads={cfg.get('n_heads', 6)}`, `head_dim={cfg.get('head_dim', 64)}`, `max_seq_len={cfg.get('max_seq_len', 2304)}`).\n"
        )
        f.write(f"- **Độ dài ngữ cảnh kiểm thử (Context Lengths):** `{set(ctx_lengths)}` tokens.\n")
        f.write(f"- **Độ dài chuỗi sinh mới (Output Length):** {output_len_val} tokens.\n")
        f.write(f"- **Kỹ thuật kiểm soát:** Warm-up trước khi đo, `torch.cuda.synchronize()` ở mọi mốc thời gian, luân phiên lượt chạy ON/OFF giữa {env_info.get('repeats', 5)} lượt repeat để giảm thiểu tối đa độ trôi nhiệt độ/xung nhịp, reset peak memory stats giữa mỗi lượt chạy.\n\n")

        f.write("## 2. Bảng Số Liệu Định Lượng So Sánh (Quantitative Results)\n\n")
        f.write("| Context | Cache Mode | Throughput (tok/s) ↑ | Decode Throughput (tok/s) ↑ | TPOT / Latency (ms) ↓ | TTFT (ms) ↓ | Peak VRAM (MB) |\n")
        f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
        for r in results:
            f.write(
                f"| {r['context_length']} | **{r['cache_mode']}** | "
                f"{r['throughput_mean']:.1f} ± {r['throughput_std']:.1f} | "
                f"{r['decode_throughput_mean']:.1f} ± {r['decode_throughput_std']:.1f} | "
                f"{r['tpot_ms_mean']:.2f} ± {r['tpot_ms_std']:.2f} | "
                f"{r['ttft_ms_mean']:.2f} ± {r['ttft_ms_std']:.2f} | "
                f"{r['peak_vram_mb_mean']:.1f} MB |\n"
            )

        f.write("\n## 3. Phân Tích & Kết Luận Kỹ Thuật Dựa Trên Số Liệu Thực Đo\n\n")
        f.write("1. **Độ Phức Tạp Thuật Toán & Cơ Chế Tăng Tốc của KV Cache:**\n")
        f.write("   - Ở chế độ **Cache OFF**, mỗi bước giải mã mô hình phải tính toán lại toàn bộ ma trận Attention từ đầu trên toàn bộ chuỗi ngữ cảnh. Chi phí tính toán attention cho bước decode thứ $t$ là $O((T_0 + t)^2)$, dẫn đến tổng chi phí decode lũy tiến theo bậc ba $O(N T_0^2 + N^2 T_0 + N^3/3)$. Do đó, thời gian sinh mỗi token (TPOT) tăng liên tục theo chiều dài ngữ cảnh.\n")
        f.write("   - Ở chế độ **Cache ON**, các tensor Key và Value của các bước trước được giữ lại trong bộ nhớ. Mỗi bước chỉ cần thực hiện phép chiếu Q, K, V cho **1 token mới** (chi phí chiếu $O(1)$ theo ngữ cảnh) và tính attention dot-product giữa vector Query mới với $T$ vị trí Key/Value đã lưu (chi phí attention $O(T)$). Nhờ vậy, chi phí decode mỗi bước giảm từ $O(T^2)$ xuống $O(T)$, triệt tiêu toàn bộ tính toán dư thừa và giữ TPOT gần như tuyến tính/phẳng.\n")
        if max_speedup > 1.0 and max_speedup_ctx is not None:
            f.write(f"   - **Kết quả đo thực tế:** KV Cache đạt tốc độ giải mã nhanh hơn tới **{max_speedup:.2f}x** so với Cache OFF tại context {max_speedup_ctx} tokens.\n")

        f.write("2. **Đánh Đổi Bộ Nhớ (Memory-Compute Tradeoff):**\n")
        f.write("   - Công thức dung lượng lý thuyết của KV Cache cho cả Key và Value:\n")
        f.write("     $$M_{KV} = 2 \\times \\text{batch\\_size} \\times n_{\\text{layers}} \\times n_{\\text{heads}} \\times \\text{seq\\_len} \\times \\text{head\\_dim} \\times \\text{sizeof(dtype)}$$\n")
        f.write("     *(Hệ số 2 phản ánh việc lưu trữ đồng thời hai tensor Key và Value cho mỗi layer)*.\n")
        f.write(f"   - Dựa trên môi trường thực thi hiện tại ({env_info.get('device', 'CPU')}), peak memory cao nhất ghi nhận được trong toàn bộ các lượt đo là **{max_vram_measured:.1f} MB**.\n")
        if "gpu_name" in env_info and max_vram_measured > 0:
            f.write(f"   - Mức tiêu thụ VRAM này hoàn toàn nằm trong giới hạn cho phép của {env_info['gpu_name']} ({env_info.get('total_vram_gb', 'N/A')} GB VRAM), phù hợp cho việc triển khai suy luận trên GPU đơn lẻ.\n")

        f.write("3. **Tính Đúng Đắn Về Mặt Số Học (Numerical Equivalence Gate):**\n")
        if numerical_result is not None:
            f.write(f"   - Sai số logits giữa Cache ON và OFF đo trực tiếp qua {numerical_result['steps']} bước decode: `max_diff = {numerical_result['max_diff']:.2e}` (ngưỡng dung sai cho phép < 1e-4: **{'[PASSED] ĐẠT CHUẨN' if numerical_result['passed'] else '[FAILED] PHÂN KỲ'}**).\n")
            f.write(f"   - Chuỗi token sinh bởi Greedy Decoding: **{'[PASSED] TRÙNG KHỚP 100%' if numerical_result['tokens_match'] else '[FAILED] KHÁC NHAU'}** giữa hai chế độ.\n")
        else:
            f.write("   - *Lưu ý:* Báo cáo này tổng hợp hiệu năng (Throughput, Latency, VRAM). Để kiểm chứng sai số logits step-by-step, tham khảo kết quả tại `tests/test_inference.py` hoặc Section 4 của `notebooks/03_kv_cache_profiling.ipynb`.\n")

    print(f"[+] Saved dynamic comprehensive Markdown report to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Run KV Cache Profiling Benchmark")
    parser.add_argument("--config", type=str, default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path to load")
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1024, 2048], help="Context lengths")
    parser.add_argument("--output_len", type=int, default=64, help="Number of tokens to generate per test")
    parser.add_argument("--repeats", type=int, default=5, help="Number of benchmark repeats (default 5)")
    parser.add_argument("--warmups", type=int, default=2, help="Number of warmup runs")
    args = parser.parse_args()

    # Load model config
    if yaml is not None and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["model"]
    else:
        cfg = {
            "vocab_size": 8192,
            "d_model": 384,
            "n_layers": 6,
            "n_heads": 6,
            "head_dim": 64,
            "intermediate_size": 1024,
            "max_seq_len": 2304,
            "weight_tying": True,
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Instantiating TransformerLM on {device}...")
    model = TransformerLM(
        vocab_size=cfg.get("vocab_size", 8192),
        d_model=cfg.get("d_model", 384),
        n_layers=cfg.get("n_layers", 6),
        n_heads=cfg.get("n_heads", 6),
        head_dim=cfg.get("head_dim", 64),
        intermediate_size=cfg.get("intermediate_size", 1024),
        max_seq_len=cfg.get("max_seq_len", 2304),
        weight_tying=cfg.get("weight_tying", True),
    ).to(device)
    model.eval()

    is_eval_mode = False
    if args.checkpoint and os.path.exists(args.checkpoint):
        from src.training.checkpoint import CheckpointManager
        print(f"[+] Loading weights from {args.checkpoint}...")
        CheckpointManager.load_checkpoint(args.checkpoint, model=model, device=device, restore_rng=False)
        is_eval_mode = True

    param_info = model.count_parameters()
    env_info = get_environment_info(device)
    env_info.update({
        "checkpoint": args.checkpoint or "None (Random Init / Architecture Profiling)",
        "evaluation_mode": is_eval_mode,
        "dtype": str(next(model.parameters()).dtype),
        "model_config": cfg,
        "total_parameters": param_info["total_parameters"],
        "non_embedding_parameters": param_info["non_embedding_parameters"],
        "batch_size": 1,
        "output_len": args.output_len,
        "repeats": args.repeats,
        "warmups": args.warmups,
        "seed": 42,
    })

    # Step-by-step numerical equivalence verification on 16 decode steps
    print("[*] Đang kiểm tra tính tương đương số học (Numerical Equivalence Gate)...")
    test_prompt = torch.randint(8, model.vocab_size, (1, 16), device=device)
    max_diff, step_diffs, tokens_match = verify_cache_equivalence(model, test_prompt, steps=16)
    numerical_result = {
        "steps": 16,
        "max_diff": max_diff,
        "passed": max_diff < 1e-4,
        "tokens_match": tokens_match,
    }
    print(f"    Max Logits Diff: {max_diff:.2e} (< 1e-4) | Tokens Match: {tokens_match}")

    results = run_benchmark_protocol(
        model=model,
        context_lengths=args.contexts,
        output_len=args.output_len,
        num_repeats=args.repeats,
        num_warmups=args.warmups,
        device=device,
    )

    export_metrics_and_figures(results, env_info, numerical_result=numerical_result)
    print("\n[+] Benchmark and profiling suite completed successfully!\n")


if __name__ == "__main__":
    main()
