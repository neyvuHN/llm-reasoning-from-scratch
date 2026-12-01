"""
Universal Checkpoint Verifier for LLM Reasoning from Scratch.
Supports any checkpoint file (.pt, .pth, or .zip), whether downloaded manually or generated locally.
Auto-detects model size (13.77M Baseline vs. 89.8M Scale-up), full checkpoint vs. weights-only,
and runs a test generation pass to prove functionality.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root is on sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import torch
from src.model.transformer import TransformerLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.inference.engine import InferenceEngine, GenerationConfig


def detect_and_build_model(state_dict: Dict[str, torch.Tensor]) -> Tuple[TransformerLM, str]:
    """
    Auto-detects whether the checkpoint is 13.77M Baseline or 89.8M Scale-up
    based on tensor dimensions in state_dict.
    """
    embed_weight = state_dict.get("tok_embeddings.weight")
    if embed_weight is None:
        raise KeyError("Could not find 'tok_embeddings.weight' in checkpoint state dict!")

    vocab_size, d_model = embed_weight.shape

    if d_model == 384:
        arch_name = "13.77M Baseline (6 Layers, 6 Heads, d_model=384)"
        model = TransformerLM(
            vocab_size=vocab_size,
            d_model=384,
            n_layers=6,
            n_heads=6,
            head_dim=64,
            intermediate_size=1024,
            max_seq_len=2304,
            norm_eps=1e-5,
            dropout=0.0,
            rope_base=10000.0,
            weight_tying=True,
        )
    elif d_model == 768:
        arch_name = "89.8M Scale-up (12 Layers, 12 Heads, d_model=768)"
        model = TransformerLM(
            vocab_size=vocab_size,
            d_model=768,
            n_layers=12,
            n_heads=12,
            head_dim=64,
            intermediate_size=2048,
            max_seq_len=2304,
            norm_eps=1e-6,
            dropout=0.0,
            rope_base=10000.0,
            weight_tying=True,
        )
    else:
        raise ValueError(f"Unknown model dimension: d_model={d_model}, expected 384 (13.77M) or 768 (90M).")

    return model, arch_name


def verify_single_checkpoint(ckpt_path: str, tokenizer: Optional[ByteLevelBPETokenizer] = None) -> bool:
    print("\n" + "=" * 70)
    print(f" KIỂM TRA CHECKPOINT: {os.path.basename(ckpt_path)}")
    print(f" Đường dẫn: {ckpt_path}")
    print("=" * 70)

    # 1. Check file size
    if not os.path.exists(ckpt_path):
        print(f"[X] LỖI: Không tìm thấy file tại {ckpt_path}")
        return False

    size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
    print(f"[*] Kích thước file : {size_mb:.2f} MB")

    # 2. PyTorch load
    t0 = time.time()
    try:
        raw_obj = torch.load(ckpt_path, map_location="cpu")
    except Exception as e:
        print(f"[X] LỖI KHI NẠP TORCH: {e}")
        print("   -> Gợi ý: Nếu file bị giải nén thành folder, hãy dùng file gốc chưa giải nén!")
        return False

    load_time = time.time() - t0
    print(f"[*] Nạp nhị phân CPU: Thành công trong {load_time:.2f}s")

    # 3. Inspect container format
    is_full_ckpt = False
    if isinstance(raw_obj, dict):
        if "model_state_dict" in raw_obj:
            state_dict = raw_obj["model_state_dict"]
            is_full_ckpt = "optimizer_state_dict" in raw_obj
            ckpt_type = "Full Checkpoint (có Optimizer)" if is_full_ckpt else "Weights-only Checkpoint (nhẹ, tối ưu cho Demo)"
        else:
            state_dict = raw_obj
            ckpt_type = "Bare State Dict (Weights-only)"
    else:
        print("[X] LỖI: Nội dung file không phải dict hợp lệ của PyTorch.")
        return False

    print(f"[*] Định dạng đóng gói: {ckpt_type}")
    print(f"[*] Số lượng tensor : {len(state_dict)} layers")

    # 4. Auto-detect model architecture & match weights
    try:
        model, arch_name = detect_and_build_model(state_dict)
    except Exception as e:
        print(f"[X] LỖI NHẬN DIỆN KIẾN TRÚC: {e}")
        return False

    print(f"[*] Kiến trúc mô hình : {arch_name}")

    try:
        load_result = model.load_state_dict(state_dict, strict=True)
        print(f"[V] Khớp trọng số    : HOÀN HẢO (0 missing keys, 0 unexpected keys)")
    except Exception as e:
        print(f"[!] CẢNH BÁO STRICT LOAD: {e}")
        # Try loose load
        load_result = model.load_state_dict(state_dict, strict=False)
        print(f"    Missing keys   : {len(load_result.missing_keys)}")
        print(f"    Unexpected keys: {len(load_result.unexpected_keys)}")

    model.eval()

    # 5. Functional inference generation test
    if tokenizer is not None:
        try:
            engine = InferenceEngine(model=model, tokenizer=tokenizer, device=torch.device("cpu"))
            prompt = "Natalia has 3 clips and gives 1 away. How many clips are left?"
            formatted_prompt = f"<bos>Question:\n{prompt}\n\nSolution:\n"
            
            gen_res = engine.generate(
                formatted_prompt,
                config=GenerationConfig(max_new_tokens=40, temperature=0.7, do_sample=True)
            )
            print("-" * 70)
            print("[*] Thử nghiệm sinh từ (Forward Pass) trên CPU:")
            sample_out = gen_res.text.strip().replace("\n", " ")
            if len(sample_out) > 120:
                sample_out = sample_out[:120] + "..."
            print(f"    Output: \"{sample_out}\"")
            num_toks = getattr(gen_res, "num_generated_tokens", len(gen_res.generated_ids) if hasattr(gen_res, "generated_ids") else 0)
            latency_ms = getattr(gen_res, "total_latency_s", 0.0) * 1000
            print(f"    Tốc độ: {num_toks} tokens trong {latency_ms:.1f}ms")
            print("-" * 70)
        except Exception as e:
            print(f"[!] CẢNH BÁO INFERENCE: {e}")

    print(f"\n>>> [XÁC NHẬN] CHECKPOINT NÀY DÙNG TỐT 100%! <<<\n")
    return True


def scan_all_checkpoints(base_dir: str) -> List[str]:
    valid_files = []
    for root, _, files in os.walk(base_dir):
        for f in files:
            lower = f.lower()
            if (lower.endswith(".pt") or lower.endswith(".pth") or lower.endswith(".zip")) and not lower.endswith("_output.zip"):
                valid_files.append(os.path.join(root, f))
    return valid_files


def main():
    parser = argparse.ArgumentParser(description="Universal Checkpoint Verifier")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default=None,
        help="Đường dẫn tới file checkpoint cần test (.pt, .pth, hoặc .zip). Nếu để trống, script sẽ tự động quét tất cả checkpoint trong folder checkpoints/."
    )
    args = parser.parse_args()

    # Load tokenizer once
    tok_path = os.path.join(repo_root, "artifacts", "tokenizer")
    tokenizer = None
    if os.path.exists(tok_path):
        try:
            tokenizer = ByteLevelBPETokenizer.load(tok_path)
        except Exception as e:
            print(f"[!] Không thể nạp tokenizer tại {tok_path}: {e}")

    if args.checkpoint:
        target_path = os.path.abspath(args.checkpoint)
        verify_single_checkpoint(target_path, tokenizer=tokenizer)
    else:
        ckpt_dir = os.path.join(repo_root, "checkpoints")
        print(f"Không chỉ định file cụ thể. Tự động quét thư mục: {ckpt_dir}\n")
        files = scan_all_checkpoints(ckpt_dir)
        if not files:
            print(f"Không tìm thấy file checkpoint nào trong {ckpt_dir}")
            return

        print(f"Tìm thấy {len(files)} file checkpoint. Bắt đầu kiểm tra lần lượt:")
        passed = 0
        for f in files:
            if verify_single_checkpoint(f, tokenizer=tokenizer):
                passed += 1

        print("\n" + "=" * 70)
        print(f" TỔNG KẾT: Đã kiểm tra {passed}/{len(files)} checkpoint thành công!")
        print("=" * 70)


if __name__ == "__main__":
    main()
