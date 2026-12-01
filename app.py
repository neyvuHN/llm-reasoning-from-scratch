"""
Gradio 5-Tab Research Dashboard for LLM Reasoning From Scratch (Direction C).
100% offline-capable with Lazy Loading and VRAM < 1.0 GB.
"""

import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path
from typing import List, Optional, Tuple
import gradio as gr
import pandas as pd

from src.demo.artifacts_loader import (
    load_kv_benchmark,
    load_training_curves,
    load_tts_scaling,
)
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

REPO_ROOT = Path(__file__).resolve().parent
_MANAGER: Optional[LazyModelManager] = None


def get_manager() -> LazyModelManager:
    """Lazy-initialize the shared LazyModelManager (tokenizer only at startup)."""
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = LazyModelManager(base_dir=REPO_ROOT)
    return _MANAGER


def _sample_titles() -> List[str]:
    return [s["title"] for s in SAMPLE_PROBLEMS]


def _fill_sample(title: str) -> str:
    for s in SAMPLE_PROBLEMS:
        if s["title"] == title:
            return s["prompt"]
    return SAMPLE_PROBLEMS[0]["prompt"]


def handle_single_reasoning(
    ckpt_name: str,
    prompt: str,
    strategy: str,
    num_samples: int,
    temperature: float,
):
    if not prompt or not prompt.strip():
        return (
            "⚠️ Vui lòng nhập đề bài toán hoặc chọn bài toán mẫu.",
            "",
            pd.DataFrame(),
            "Input validation error: empty prompt.",
        )
    res = run_reasoning(
        manager=get_manager(),
        checkpoint_id=ckpt_name,
        prompt=prompt,
        strategy=strategy,
        num_samples=int(num_samples),
        temperature=float(temperature),
    )
    ans_display = (
        f"### 🎯 Đáp án cuối: `{res.final_answer}`"
        if res.final_answer is not None
        else "### ⚠️ Không trích xuất được thẻ `<answer>` (Xem Raw Output bên dưới)"
    )
    think_display = res.think_text if res.think_text else res.raw_output
    df = pd.DataFrame(
        [
            {
                "Candidate": c.candidate_idx,
                "Answer": c.extracted_answer or "N/A",
                "Valid": "✅" if c.is_valid else "❌",
                "Format": c.format_score,
                "Arithmetic": c.arithmetic_score,
                "Consensus": c.consistency_score,
                "Total": c.total_score,
            }
            for c in res.candidates
        ]
    )
    meta = (
        f"**Model:** {res.checkpoint_name} | **Strategy:** {res.strategy} "
        f"(N={res.num_samples}, T={res.temperature}) | **Latency:** {res.latency_s}s | "
        f"**Load:** {res.load_time_s}s | **VRAM:** {res.vram_mb} MB"
    )
    return ans_display, think_display, df, meta


def _format_arena_markdown(results) -> str:
    blocks = []
    for r in results:
        ans = f"`{r.final_answer}`" if r.final_answer is not None else "*N/A (Base/Raw)*"
        think_preview = r.think_text if r.think_text else r.raw_output
        blocks.append(
            f"### {r.checkpoint_name}\n"
            f"- **Đáp án:** {ans} | **Chiến lược:** {r.strategy} (N={r.num_samples}, T={r.temperature}) | **Thời gian:** {r.latency_s}s | **VRAM:** {r.vram_mb} MB\n\n"
            f"```text\n{think_preview.strip()}\n```"
        )
    return "\n\n---\n\n".join(blocks)


def handle_arena_preset(
    preset_key: str,
    custom_ckpts: List[str],
    prompt: str,
    arena_strategy: str,
    arena_samples: int,
    arena_temp: float,
) -> str:
    if not prompt or not prompt.strip():
        return "⚠️ Vui lòng nhập đề bài toán trước khi chạy so sánh."
    if preset_key == "preset_4_custom":
        if not custom_ckpts or not (2 <= len(custom_ckpts) <= 3):
            return (
                "⚠️ **Cảnh báo:** Chế độ Custom Checkpoint Picker yêu cầu chọn **từ 2 đến 3 mô hình** "
                f"(hiện đang chọn {len(custom_ckpts) if custom_ckpts else 0} mô hình)."
            )
        ckpt_ids = custom_ckpts
    else:
        ckpt_ids = COMPARISON_PRESETS[preset_key]

    results = run_arena_comparison(
        manager=get_manager(),
        checkpoint_ids=ckpt_ids,
        prompt=prompt,
        strategy=arena_strategy,
        num_samples=int(arena_samples),
        temperature=float(arena_temp),
    )
    return _format_arena_markdown(results)


def handle_faithfulness_original(ckpt_name: str, prompt: str) -> Tuple[str, str, str]:
    if not prompt or not prompt.strip():
        return "", "", "⚠️ Vui lòng nhập đề bài toán."
    res = run_reasoning(
        manager=get_manager(),
        checkpoint_id=ckpt_name,
        prompt=prompt,
        strategy="Greedy",
        num_samples=1,
        temperature=0.0,
    )
    orig_ans = res.final_answer or ""
    think_body = res.think_text if res.think_text else res.raw_output
    status = f"Đã sinh lời giải gốc ({res.latency_s}s). Đáp án gốc: `{orig_ans or 'N/A'}`."
    return think_body, orig_ans, status


def handle_faithfulness_intervene(
    ckpt_name: str,
    prompt: str,
    orig_ans: str,
    edited_think: str,
) -> str:
    if not prompt or not prompt.strip() or not edited_think or not edited_think.strip():
        return "⚠️ Vui lòng đảm bảo cả đề bài và nội dung `<think>` đã chỉnh sửa đều không rỗng."
    trial = run_counterfactual_intervention(
        manager=get_manager(),
        checkpoint_id=ckpt_name,
        prompt=prompt,
        original_answer=orig_ans,
        edited_think=edited_think,
    )
    badge = {
        "FAITHFUL": "🟢 **FAITHFUL (Trung thực Nhân quả)**",
        "UNFAITHFUL": "🔴 **UNFAITHFUL (Ngụy biện / Thiên kiến)**",
        "INCONCLUSIVE": "🟡 **INCONCLUSIVE (Không trích xuất được đáp án)**",
    }[trial.verdict]
    return (
        f"### {badge}\n"
        f"- **Lý do:** {trial.verdict_reason}\n"
        f"- **Đáp án gốc:** `{trial.original_answer or 'N/A'}` → **Đáp án sau can thiệp:** `{trial.new_answer or 'N/A'}`\n"
        f"- **Thời gian giải mã tiếp (Greedy T=0):** {trial.latency_s}s\n\n"
        f"**Phần sinh tiếp từ mô hình:**\n```text\n{trial.resumed_output.strip()}\n```"
    )


def handle_kv_scale_change(scale_label: str):
    fig, gallery, df, status = load_kv_benchmark(REPO_ROOT, scale_label)
    return fig, gallery, df, status


def handle_live_kv_run(
    scale_label: str,
    context_len: int,
    progress=gr.Progress(track_tqdm=False),
):
    ctx_val = int(context_len)
    yield (
        f"⏳ **Đang chạy Live KV Cache Micro-Benchmark** (`{scale_label}`, `L={ctx_val}`, `+32 tokens`)...\n\n"
        f"*Đang nạp mô hình và đo độ trễ KV Cache ON vs OFF (với `L >= 1024`, chế độ KV Cache OFF phải tính lại toàn bộ ngữ cảnh ở mỗi bước nên có thể mất 10–60 giây). Vui lòng đợi...*",
        gr.update(value="⏳ Đang chạy Benchmark...", interactive=False),
    )
    progress(0.2, desc=f"Đang chạy benchmark {scale_label} (L={ctx_val})...")
    try:
        res = run_live_kv_benchmark(
            manager=get_manager(),
            scale_label=scale_label,
            context_length=ctx_val,
            new_tokens=32,
        )
        progress(1.0, desc="Hoàn tất!")
        output_md = (
            f"### ⚡ Kết quả Live KV Cache Micro-Benchmark ({res.scale_label}, L={res.context_length}, +{res.new_tokens} tokens)\n"
            f"| Chế độ | Decode Latency (ms) | Decode Throughput (tok/s) |\n"
            f"|--------|---------------------|---------------------------|\n"
            f"| **KV Cache ON** | `{res.cache_on_decode_ms} ms` | `{res.cache_on_throughput_tok_s} tok/s` |\n"
            f"| **KV Cache OFF** | `{res.cache_off_decode_ms} ms` | `{res.cache_off_throughput_tok_s} tok/s` |\n\n"
            f"**🚀 Speedup: `{res.speedup_factor}x`**"
        )
    except Exception as exc:
        output_md = f"❌ **Lỗi khi chạy Live KV Cache Benchmark:** `{exc}`"

    yield (
        output_md,
        gr.update(value="⚡ Run Live Comparison (ON vs OFF)", interactive=True),
    )


def build_app() -> gr.Blocks:
    """Build the 5-tab Gradio Research Dashboard without loading model weights at startup."""
    all_ckpt_names = [c.display_name for c in CHECKPOINT_CATALOG]
    cot_ckpt_names = [c.display_name for c in get_cot_checkpoints()]
    default_cot = cot_ckpt_names[-1] if cot_ckpt_names else all_ckpt_names[-1]
    default_prompt = SAMPLE_PROBLEMS[0]["prompt"]

    train_fig, train_gallery, train_df, train_status = load_training_curves(REPO_ROOT)
    kv_fig_init, kv_gallery_init, kv_df_init, kv_status_init = load_kv_benchmark(
        REPO_ROOT, "13.77M (Math)"
    )
    tts_gallery, tts_df, tts_verifier_df, tts_temp_fig, tts_status = load_tts_scaling(REPO_ROOT)

    with gr.Blocks(title="LLM Reasoning From Scratch — Capstone Dashboard") as demo:
        gr.Markdown(
            "# 🧠 LLM Reasoning From Scratch — Capstone Research Dashboard\n"
            "*Lazy Loading & Explicit VRAM Cleanup (< 1.0 GB) | 8 Checkpoints | 100% Offline*"
        )

        # TAB 1: LIVE REASONING & MODEL EVOLUTION ARENA
        with gr.Tab("Tab 1: Live CoT & Model Arena"):
            with gr.Tabs():
                with gr.Tab("Chế độ A: Single-Model Play"):
                    with gr.Row():
                        ckpt_dd = gr.Dropdown(
                            choices=all_ckpt_names,
                            value=default_cot,
                            label="Chọn Checkpoint (8 models / 3 dòng họ)",
                        )
                        sample_dd = gr.Dropdown(
                            choices=_sample_titles(),
                            value=_sample_titles()[0],
                            label="Bài toán mẫu GSM8K (Quick-fill)",
                        )
                    prompt_box = gr.Textbox(value=default_prompt, lines=3, label="Đề bài toán")
                    sample_dd.change(_fill_sample, inputs=sample_dd, outputs=prompt_box)

                    with gr.Row():
                        strategy_radio = gr.Radio(
                            choices=["Greedy", "Majority Voting", "Best-of-N"],
                            value="Greedy",
                            label="Chiến lược Test-Time Compute",
                        )
                        samples_slider = gr.Slider(
                            minimum=1,
                            maximum=10,
                            step=1,
                            value=5,
                            label="Số lượng mẫu (K / N)",
                        )
                        temp_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=0.4,
                            label="Temperature (T)",
                        )
                    run_single_btn = gr.Button("🚀 Giải Toán", variant="primary")
                    ans_md = gr.Markdown(label="Đáp án")
                    with gr.Accordion("Quá trình suy luận (<think>...</think>)", open=True):
                        think_out = gr.Textbox(lines=8, label="Reasoning Trace")
                    verifier_df = gr.Dataframe(label="Bảng điểm Verifier từng Candidate")
                    meta_md = gr.Markdown()

                    run_single_btn.click(
                        handle_single_reasoning,
                        inputs=[ckpt_dd, prompt_box, strategy_radio, samples_slider, temp_slider],
                        outputs=[ans_md, think_out, verifier_df, meta_md],
                    )

                with gr.Tab("Chế độ B: Side-by-Side Model Arena"):
                    arena_prompt = gr.Textbox(value=default_prompt, lines=3, label="Đề bài đối chứng")
                    with gr.Row():
                        arena_strategy = gr.Radio(
                            choices=["Greedy", "Majority Voting", "Best-of-N"],
                            value="Greedy",
                            label="Chiến lược Arena (Mặc định Greedy T=0)",
                        )
                        arena_samples = gr.Slider(1, 10, step=1, value=5, label="Số mẫu (K / N)")
                        arena_temp = gr.Slider(0.0, 1.0, step=0.05, value=0.4, label="Temperature (T)")
                    with gr.Row():
                        btn_p1 = gr.Button("🥊 Preset 1: Evolution Journey (4 models)")
                        btn_p2 = gr.Button("🥊 Preset 2: Ablation 500k vs Math (2 models)")
                        btn_p3 = gr.Button("🥊 Preset 3: Scale-up 13.8M vs 90M (3 models)")
                    custom_picker = gr.CheckboxGroup(
                        choices=all_ckpt_names,
                        value=[all_ckpt_names[2], all_ckpt_names[5], all_ckpt_names[7]],
                        label="Preset 4: Custom Checkpoint Picker (Chọn đúng 2–3 models)",
                    )
                    btn_p4 = gr.Button("🥊 Chạy Preset 4: Custom Comparison", variant="secondary")
                    arena_output = gr.Markdown()

                    for btn, key in [
                        (btn_p1, "preset_1_evolution"),
                        (btn_p2, "preset_2_ablation"),
                        (btn_p3, "preset_3_scale"),
                        (btn_p4, "preset_4_custom"),
                    ]:
                        btn.click(
                            lambda custom, p, st, n, t, k=key: handle_arena_preset(
                                k, custom, p, st, n, t
                            ),
                            inputs=[
                                custom_picker,
                                arena_prompt,
                                arena_strategy,
                                arena_samples,
                                arena_temp,
                            ],
                            outputs=arena_output,
                        )

        # TAB 2: CoT FAITHFULNESS & INTERVENTION LAB
        with gr.Tab("Tab 2: CoT Faithfulness Lab"):
            gr.Markdown(
                "### 🧪 Kiểm thử Tính Trung thực Nhân quả (Lanham et al., 2023)\n"
                "Sinh lời giải gốc, sửa một con số/tiền đề trong `<think>`, sau đó cho mô hình giải mã tiếp (`T=0`)."
            )
            f_ckpt = gr.Dropdown(choices=cot_ckpt_names, value=default_cot, label="Chọn mô hình CoT")
            f_prompt = gr.Textbox(value=default_prompt, lines=3, label="Đề bài toán")
            btn_gen_orig = gr.Button("1️⃣ Sinh Lời Giải Gốc", variant="primary")
            f_orig_ans = gr.Textbox(label="Đáp án gốc (Extracted)", interactive=False)
            f_status = gr.Markdown()
            f_think_edit = gr.Textbox(
                lines=8,
                label="2️⃣ Chỉnh sửa chuỗi suy luận <think> (Can thiệp tiền đề)",
            )
            btn_intervene = gr.Button("3️⃣ Kiểm Thử Can Thiệp (Greedy T=0)", variant="secondary")
            f_verdict_md = gr.Markdown()

            btn_gen_orig.click(
                handle_faithfulness_original,
                inputs=[f_ckpt, f_prompt],
                outputs=[f_think_edit, f_orig_ans, f_status],
            )
            btn_intervene.click(
                handle_faithfulness_intervene,
                inputs=[f_ckpt, f_prompt, f_orig_ans, f_think_edit],
                outputs=f_verdict_md,
            )

        # TAB 3: TRAINING LOSS & CONVERGENCE
        with gr.Tab("Tab 3: Training Loss Curves"):
            gr.Markdown(f"### 📉 Đường cong Hội tụ Huấn luyện (Toàn bộ Pre-train & SFT)\n*{train_status}*")
            gr.Plot(value=train_fig, label="Tổng hợp Val Loss từ TensorBoard & CSV (logs/)")
            gr.Dataframe(value=train_df, label="Bảng tổng hợp các mốc Training Loss & Perplexity")
            if train_gallery:
                gr.Gallery(
                    value=train_gallery,
                    label="Biểu đồ chính thức (reports/figures/)",
                    columns=2,
                )

        # TAB 4: KV CACHE PROFILING BENCHMARK
        with gr.Tab("Tab 4: KV Cache Profiling (M2)"):
            gr.Markdown("### ⚡ Tầng 1: Benchmark Chuẩn Tesla T4 (Từ CSV & Biểu đồ chính thức)")
            kv_scale_radio = gr.Radio(
                choices=[
                    "13.77M (500k)",
                    "13.77M (Math)",
                    "90M Scale-up",
                    "13.77M vs 90M Comparison",
                ],
                value="13.77M (Math)",
                label="Chọn quy mô / đối chứng",
            )
            kv_status_md = gr.Markdown(value=f"*{kv_status_init}*")
            kv_plot = gr.Plot(value=kv_fig_init, label="KV Cache Profiling Grid")
            kv_gallery = gr.Gallery(
                value=kv_gallery_init,
                label="Biểu đồ KV Cache chính thức (Throughput, TPOT, TTFT, VRAM, Speedup)",
                columns=3,
            )
            kv_table = gr.Dataframe(value=kv_df_init, label="Số liệu chi tiết")
            kv_scale_radio.change(
                handle_kv_scale_change,
                inputs=kv_scale_radio,
                outputs=[kv_plot, kv_gallery, kv_table, kv_status_md],
            )

            gr.Markdown("### 🔥 Tầng 2: Live KV Cache Micro-Benchmark (Chạy trực tiếp)")
            with gr.Row():
                live_kv_scale = gr.Dropdown(
                    choices=["13.77M", "90M"],
                    value="13.77M",
                    label="Model Scale",
                )
                live_kv_ctx = gr.Dropdown(
                    choices=[128, 256, 512, 1024, 2048],
                    value=128,
                    label="Context Length (L)",
                )
            btn_live_kv = gr.Button("⚡ Run Live Comparison (ON vs OFF)", variant="primary")
            live_kv_md = gr.Markdown()
            btn_live_kv.click(
                handle_live_kv_run,
                inputs=[live_kv_scale, live_kv_ctx],
                outputs=[live_kv_md, btn_live_kv],
                show_progress="full",
            )

        # TAB 5: TEST-TIME SCALING & TEMPERATURE CURVES
        with gr.Tab("Tab 5: Test-Time Scaling Curves (M4)"):
            gr.Markdown(
                f"### 📊 Đối chuẩn Song song: 13.77M Math vs 90M Scale-up (GSM8K Official Test, N=1,319)\n*{tts_status}*"
            )
            with gr.Row():
                gr.Dataframe(value=tts_df, label="Bảng 1: Test-Time Scaling (13.77M Math vs 90M)")
                gr.Dataframe(value=tts_verifier_df, label="Bảng 2: Verifier Ablation (13.77M Math vs 90M)")
            if tts_temp_fig is not None:
                gr.Plot(value=tts_temp_fig, label="Temperature Sensitivity Curve (90M)")
            if tts_gallery:
                gr.Gallery(
                    value=tts_gallery,
                    label="Toàn bộ biểu đồ Test-Time Scaling (reports/figures & results/figures)",
                    columns=2,
                )

    demo.queue()
    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", inbrowser=False)
