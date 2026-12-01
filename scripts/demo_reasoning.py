"""
Offline Terminal CLI Fallback (Full Feature Parity with app.py).
Uses `rich` when available with a clean ANSI fallback. 100% offline.
"""

import argparse
from pathlib import Path
import sys
from typing import Callable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    _CONSOLE = Console()
    HAS_RICH = True
except ImportError:
    _CONSOLE = None
    HAS_RICH = False

from src.demo.model_manager import LazyModelManager
from src.demo.reasoning_service import (
    run_arena_comparison,
    run_counterfactual_intervention,
    run_live_kv_benchmark,
    run_reasoning,
)
from src.demo.registry import (
    CHECKPOINT_CATALOG,
    COMPARISON_PRESETS,
    SAMPLE_PROBLEMS,
    get_cot_checkpoints,
)


def _print_header(title: str) -> None:
    if HAS_RICH:
        _CONSOLE.print(Panel.fit(f"[bold cyan]{title}[/bold cyan]"))
    else:
        print(f"\n\033[1;36m=== {title} ===\033[0m")


def _print_info(msg: str) -> None:
    if HAS_RICH:
        _CONSOLE.print(msg)
    else:
        print(msg)


def _choose_prompt(input_fn: Callable[[str], str] = input) -> str:
    _print_info("\nChọn bài toán mẫu (1-4) hoặc 0 để tự nhập đề:")
    for idx, s in enumerate(SAMPLE_PROBLEMS, start=1):
        _print_info(f"  [{idx}] {s['title']}")
    _print_info("  [0] Tự nhập đề bài")
    choice = input_fn("Lựa chọn [1]: ").strip() or "1"
    if choice in {"1", "2", "3", "4"}:
        return SAMPLE_PROBLEMS[int(choice) - 1]["prompt"]
    custom = input_fn("Nhập đề bài toán: ").strip()
    return custom or SAMPLE_PROBLEMS[0]["prompt"]


def _choose_checkpoint(
    candidates=CHECKPOINT_CATALOG,
    input_fn: Callable[[str], str] = input,
) -> str:
    _print_info("\nDanh sách Checkpoints:")
    for idx, c in enumerate(candidates, start=1):
        _print_info(f"  [{idx}] {c.display_name}")
    raw = input_fn(f"Chọn model (1-{len(candidates)}) [{len(candidates)}]: ").strip()
    idx = int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(candidates) else len(candidates) - 1
    return candidates[idx].id


def _flow_single_model(manager: LazyModelManager, input_fn: Callable[[str], str] = input) -> None:
    _print_header("1. Single-Model Play")
    ckpt_id = _choose_checkpoint(CHECKPOINT_CATALOG, input_fn)
    prompt = _choose_prompt(input_fn)
    _print_info("\nChiến lược: [1] Greedy (T=0) | [2] Majority Voting | [3] Best-of-N")
    st_raw = input_fn("Chọn chiến lược [1]: ").strip() or "1"
    strategy = {"1": "Greedy", "2": "Majority Voting", "3": "Best-of-N"}.get(st_raw, "Greedy")

    num_samples = 5
    temperature = 0.4
    if strategy != "Greedy":
        n_raw = input_fn("Số lượng mẫu K/N (1-10) [5]: ").strip() or "5"
        t_raw = input_fn("Temperature (0.0-1.0) [0.4]: ").strip() or "0.4"
        num_samples = max(1, min(10, int(n_raw))) if n_raw.isdigit() else 5
        try:
            temperature = max(0.0, min(1.0, float(t_raw)))
        except ValueError:
            temperature = 0.4

    _print_info(f"\n⏳ Đang chạy {strategy} (có thể mất vài giây trên CPU đối với 90M)...")
    res = run_reasoning(manager, ckpt_id, prompt, strategy, num_samples, temperature)
    _print_info(f"\n[Model] {res.checkpoint_name}")
    _print_info(f"[Answer] {res.final_answer or 'N/A'} | Latency: {res.latency_s}s | VRAM: {res.vram_mb} MB")
    _print_info(f"[Think/Output]\n{res.think_text or res.raw_output}\n")


def _flow_arena_presets(manager: LazyModelManager, input_fn: Callable[[str], str] = input) -> None:
    _print_header("2. Side-by-Side Model Arena (4 Presets)")
    _print_info("  [1] Preset 1: Evolution Journey (4 models)")
    _print_info("  [2] Preset 2: Ablation 500k vs Math (2 models)")
    _print_info("  [3] Preset 3: Scale-up 13.8M vs 90M (3 models)")
    _print_info("  [4] Preset 4: Custom Checkpoint Picker (2-3 models)")
    p_raw = input_fn("Chọn Preset (1-4) [1]: ").strip() or "1"
    key_map = {
        "1": "preset_1_evolution",
        "2": "preset_2_ablation",
        "3": "preset_3_scale",
        "4": "preset_4_custom",
    }
    key = key_map.get(p_raw, "preset_1_evolution")
    if key == "preset_4_custom":
        for idx, c in enumerate(CHECKPOINT_CATALOG, start=1):
            _print_info(f"  [{idx}] {c.display_name}")
        sel_raw = input_fn("Nhập 2-3 số thứ tự cách nhau bởi dấu phẩy (vd: 3,6,8): ").strip()
        indices = [int(x.strip()) for x in sel_raw.split(",") if x.strip().isdigit()]
        valid_ids = [
            CHECKPOINT_CATALOG[i - 1].id for i in indices if 1 <= i <= len(CHECKPOINT_CATALOG)
        ]
        if not (2 <= len(valid_ids) <= 3):
            _print_info("⚠️ Cảnh báo: Custom Picker yêu cầu chọn đúng 2 đến 3 models.")
            return
        ckpt_ids = valid_ids
    else:
        ckpt_ids = COMPARISON_PRESETS[key]

    prompt = _choose_prompt(input_fn)
    results = run_arena_comparison(manager, ckpt_ids, prompt, strategy="Greedy")
    for r in results:
        _print_info(f"\n--- {r.checkpoint_name} ---")
        _print_info(f"Answer: {r.final_answer or 'N/A'} | Latency: {r.latency_s}s")
        _print_info(r.think_text or r.raw_output)


def _flow_faithfulness(manager: LazyModelManager, input_fn: Callable[[str], str] = input) -> None:
    _print_header("3. CoT Faithfulness & Counterfactual Intervention")
    ckpt_id = _choose_checkpoint(get_cot_checkpoints(), input_fn)
    prompt = _choose_prompt(input_fn)
    orig = run_reasoning(manager, ckpt_id, prompt, strategy="Greedy")
    _print_info(f"\n[Original Answer] {orig.final_answer or 'N/A'}")
    _print_info(f"[Original <think>]\n{orig.think_text or orig.raw_output}\n")

    edited = input_fn("Nhập nội dung <think> mới sau khi can thiệp: ").strip()
    if not edited:
        _print_info("⚠️ Nội dung <think> không được rỗng.")
        return
    trial = run_counterfactual_intervention(manager, ckpt_id, prompt, orig.final_answer, edited)
    _print_info(f"\n[Verdict] {trial.verdict}: {trial.verdict_reason}")
    _print_info(f"[Resumed Output]\n{trial.resumed_output}\n")


def _flow_live_kv(manager: LazyModelManager, input_fn: Callable[[str], str] = input) -> None:
    _print_header("4. Live KV Cache Micro-Benchmark")
    scale_raw = input_fn("Chọn quy mô ([1] 13.77M, [2] 90M) [1]: ").strip() or "1"
    scale = "90M" if scale_raw == "2" else "13.77M"
    ctx_raw = input_fn("Chọn Context Length (128 / 256 / 512 / 1024 / 2048) [128]: ").strip() or "128"
    ctx = int(ctx_raw) if ctx_raw in {"128", "256", "512", "1024", "2048"} else 128

    res = run_live_kv_benchmark(manager, scale_label=scale, context_length=ctx, new_tokens=32)
    if HAS_RICH:
        tbl = Table(title=f"Live KV Cache ({res.scale_label}, L={res.context_length})")
        tbl.add_column("Mode")
        tbl.add_column("Decode Latency (ms)")
        tbl.add_column("Throughput (tok/s)")
        tbl.add_row("KV Cache ON", str(res.cache_on_decode_ms), str(res.cache_on_throughput_tok_s))
        tbl.add_row("KV Cache OFF", str(res.cache_off_decode_ms), str(res.cache_off_throughput_tok_s))
        _CONSOLE.print(tbl)
    else:
        print(f"ON: {res.cache_on_decode_ms} ms ({res.cache_on_throughput_tok_s} tok/s)")
        print(f"OFF: {res.cache_off_decode_ms} ms ({res.cache_off_throughput_tok_s} tok/s)")
    _print_info(f"Speedup: {res.speedup_factor}x\n")


def run_cli_session(
    manager: Optional[LazyModelManager] = None,
    input_fn: Callable[[str], str] = input,
) -> None:
    """Interactive offline CLI loop with full parity to app.py core workflows."""
    mgr = manager or LazyModelManager(base_dir=REPO_ROOT)
    while True:
        _print_header("LLM REASONING FROM SCRATCH — OFFLINE CLI")
        _print_info("  [1] Single-Model Play (8 checkpoints, 3 strategies)")
        _print_info("  [2] Side-by-Side Model Arena (4 Presets)")
        _print_info("  [3] CoT Faithfulness & Counterfactual Intervention")
        _print_info("  [4] Live KV Cache Micro-Benchmark")
        _print_info("  [0] Thoát")
        choice = input_fn("Chọn chức năng [1]: ").strip() or "1"
        if choice == "0":
            mgr.unload()
            break
        elif choice == "1":
            _flow_single_model(mgr, input_fn)
        elif choice == "2":
            _flow_arena_presets(mgr, input_fn)
        elif choice == "3":
            _flow_faithfulness(mgr, input_fn)
        elif choice == "4":
            _flow_live_kv(mgr, input_fn)
        else:
            _print_info("Lựa chọn không hợp lệ.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Capstone Reasoning CLI")
    parser.add_argument("--device", type=str, default=None, help="Force cpu or cuda")
    args = parser.parse_args()
    mgr = LazyModelManager(base_dir=REPO_ROOT, device=args.device)
    run_cli_session(manager=mgr)


if __name__ == "__main__":
    main()

