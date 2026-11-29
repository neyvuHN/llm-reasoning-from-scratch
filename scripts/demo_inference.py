"""
Interactive Demonstration Script for Milestone 2:
1. PyTorch Transformer forward pass & parameter summary.
2. Robust Checkpoint loading with step-based selection and metadata validation.
3. Numerical Logits Equivalence verification (Cache ON vs Cache OFF, max_diff < 1e-4).
4. Autoregressive text generation (Greedy vs Temperature Sampling).
5. Quick latency and throughput comparison between Cache ON and OFF.
"""

import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import glob
import re
import time
from typing import Optional, List, Dict, Any, Tuple
import torch

try:
    import yaml
except ImportError:
    yaml = None

from src.model.transformer import TransformerLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.training.checkpoint import CheckpointManager
from src.inference.engine import InferenceEngine, GenerationConfig, verify_cache_equivalence


def find_best_checkpoint(checkpoint_arg: Optional[str] = None) -> Optional[str]:
    """
    Selects the best available checkpoint robustly.
    If checkpoint_arg is explicitly specified by user, it resolves files, directories,
    and automatically reconstructs unzipped PyTorch checkpoints if needed.
    """
    if checkpoint_arg is not None:
        # 1. Normalize accidental Kaggle URL / web prefix
        clean_path = checkpoint_arg
        if "/kaggle/input/datasets/" in clean_path:
            clean_path = re.sub(r"/kaggle/input/datasets/[^/]+/", "/kaggle/input/", clean_path)

        if not os.path.exists(clean_path) and os.path.exists(checkpoint_arg):
            clean_path = checkpoint_arg

        # 2. If it is already a valid file, return directly
        if os.path.isfile(clean_path):
            return clean_path

        # 3. If it is a directory, check for .pt files or unzipped PyTorch structure
        if os.path.isdir(clean_path):
            pt_files = glob.glob(os.path.join(clean_path, "**/*.pt"), recursive=True)
            if pt_files:
                # Return the best .pt candidate
                for f in pt_files:
                    if "best" in os.path.basename(f).lower():
                        return f
                return pt_files[0]

            # Check if directory contains an unzipped PyTorch checkpoint (data.pkl or tmp_ckpt_*)
            subdirs = [os.path.join(clean_path, d) for d in os.listdir(clean_path) if os.path.isdir(os.path.join(clean_path, d))]
            is_unzipped = (
                os.path.exists(os.path.join(clean_path, "data.pkl")) or
                any(os.path.exists(os.path.join(sd, "data.pkl")) for sd in subdirs)
            )
            if is_unzipped:
                out_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else tempfile.gettempdir()
                target_base = os.path.join(out_dir, "best_m0_recovered")
                target_pt = f"{target_base}.pt"
                print(f"[*] Phát hiện checkpoint PyTorch dạng giải nén. Đang đóng gói lại thành: {target_pt}...")
                shutil.make_archive(target_base, "zip", clean_path)
                os.replace(f"{target_base}.zip", target_pt)
                print(f"✅ Đã khôi phục checkpoint thành công tại: {target_pt}")
                return target_pt

        raise FileNotFoundError(f"Checkpoint override path specified but does not exist: {checkpoint_arg}")

    search_dirs = [
        "checkpoints/pretrain",
        "checkpoints",
        "/kaggle/input",
    ]
    candidates = []
    for d in search_dirs:
        if os.path.exists(d):
            candidates.extend(glob.glob(os.path.join(d, "**/*.pt"), recursive=True))

    if not candidates:
        return None

    # Priority 1: Check for named best checkpoints
    for c in candidates:
        name = os.path.basename(c).lower()
        if "best" in name and "opt" not in name:
            return c

    # Priority 2: Extract step number from filename (e.g. step_15000.pt, ckpt_200k.pt)
    step_pattern = re.compile(r"(?:step|iter|ckpt)[_-]?(\d+)", re.IGNORECASE)
    scored_candidates = []
    for c in candidates:
        match = step_pattern.search(os.path.basename(c))
        step_val = int(match.group(1)) if match else -1
        scored_candidates.append((step_val, os.path.getmtime(c), c))

    # Sort by step value, then by file modification time
    scored_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return scored_candidates[0][2]


def main():
    parser = argparse.ArgumentParser(description="Milestone 2: Inference & KV Cache Demo")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--tokenizer_dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--prompt", type=str, default="Once upon a time, in a small village,")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 70)
    print("      MILESTONE 2: AUTOREGRESSIVE INFERENCE & KV CACHE DEMO")
    print("=" * 70)
    print(f"[*] Execution Device: {device}")

    # 1. Load config and instantiate model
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

    print("\n--- 1. Instantiating Decoder-Only Transformer ---")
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

    param_info = model.count_parameters()
    print(f"Total Parameters:        {param_info['total_parameters']:,}")
    print(f"Non-Embedding Params:    {param_info['non_embedding_parameters']:,}")

    # 2. Checkpoint Loading with robust selection
    print("\n--- 2. Checkpoint / Weights Loading ---")
    ckpt_path = find_best_checkpoint(args.checkpoint)
    if ckpt_path and os.path.exists(ckpt_path):
        print(f"[*] Loading validated checkpoint: {ckpt_path}")
        CheckpointManager.load_checkpoint(ckpt_path, model=model, device=device, restore_rng=False)
        print("[+] Checkpoint successfully loaded into model.")
    else:
        print("[!] No pre-trained checkpoint found; running in DEBUG mode with initialized weights.")

    # 3. Load Tokenizer
    tokenizer = None
    if os.path.exists(args.tokenizer_dir):
        try:
            tokenizer = ByteLevelBPETokenizer.load(args.tokenizer_dir)
            print(f"[+] Loaded Byte-level BPE Tokenizer from {args.tokenizer_dir} (Vocab: {len(tokenizer)})")
            if len(tokenizer) != model.vocab_size:
                print(f"[!] Warning: Tokenizer size ({len(tokenizer)}) differs from model vocab size ({model.vocab_size})!")
        except Exception as e:
            print(f"[!] Warning: Tokenizer loading failed ({e}). Running with raw token IDs.")

    engine = InferenceEngine(model=model, tokenizer=tokenizer, device=device)

    # 4. Numerical Equivalence Verification (Tokens & Step-by-Step Logits across Prefill + Decode)
    print("\n--- 3. Numerical Equivalence Verification (Prefill & Decode Steps) ---")
    test_prompt = [10, 45, 128, 92, 500]
    prompt_tensor = torch.tensor([test_prompt], dtype=torch.long, device=device)

    # Step-by-step decode logits difference
    max_logits_diff, step_diffs, tokens_match = verify_cache_equivalence(
        model=model, input_ids=prompt_tensor, steps=16
    )

    print(f"Prompt IDs:               {test_prompt}")
    print(f"Verification Steps:       16 (1 Prefill + 15 Decode Steps)")
    print(f"Max Logits Absolute Diff: {max_logits_diff:.2e} (Tolerance Threshold: < 1e-4)")
    print(f"Step Diffs (first 5):     {[round(d, 8) for d in step_diffs[:5]]}")
    print(f"Token Equivalence:        {'[PASSED] 100% IDENTICAL' if tokens_match else '[FAILED] TOKENS DIFFER'}")
    print(f"Numerical Gate:           {'[PASSED] TOLERANCE MET' if max_logits_diff < 1e-4 else '[FAILED] DIVERGED'}")

    # 5. Autoregressive Generation Demo
    print(f"\n--- 4. Autoregressive Generation Demo ---")
    input_prompt = args.prompt if tokenizer is not None else [10, 45, 128, 92, 500]
    print(f"Input Prompt: {input_prompt if tokenizer is not None else test_prompt}")

    # A. Greedy Generation
    print("\n[A] Greedy Decoding (temperature=0.0, use_cache=True):")
    res_greedy = engine.generate(
        input_prompt,
        config=GenerationConfig(max_new_tokens=args.max_new_tokens, use_cache=True, do_sample=False),
    )
    if res_greedy.generated_text:
        print(f"Output: {res_greedy.generated_text}")
    print(
        f"[Stats] Generated {res_greedy.num_generated_tokens} tokens in {res_greedy.total_latency_s*1000:.1f}ms "
        f"({res_greedy.throughput_tokens_per_s:.1f} tok/s | Decode: {res_greedy.decode_throughput_tokens_per_s:.1f} tok/s) "
        f"| TTFT: {res_greedy.ttft_s*1000:.2f}ms | TPOT: {res_greedy.tpot_s*1000:.2f}ms"
    )

    # B. Temperature Sampling
    print("\n[B] Temperature Sampling (T=0.8, Top-p=0.95, seed=42, use_cache=True):")
    res_sample = engine.generate(
        input_prompt,
        config=GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            seed=42,
        ),
    )
    if res_sample.generated_text:
        print(f"Output: {res_sample.generated_text}")
    print(
        f"[Stats] Generated {res_sample.num_generated_tokens} tokens in {res_sample.total_latency_s*1000:.1f}ms "
        f"({res_sample.throughput_tokens_per_s:.1f} tok/s | Decode: {res_sample.decode_throughput_tokens_per_s:.1f} tok/s) "
        f"| TTFT: {res_sample.ttft_s*1000:.2f}ms | TPOT: {res_sample.tpot_s*1000:.2f}ms"
    )

    # 6. Mini Latency Comparison
    print("\n--- 5. Quick Latency Comparison (Cache ON vs OFF) ---")
    long_prompt = [100] * 256  # 256-token prompt
    t_on = engine.generate(long_prompt, config=GenerationConfig(max_new_tokens=32, use_cache=True, do_sample=False, stop_token_ids=[]))
    t_off = engine.generate(long_prompt, config=GenerationConfig(max_new_tokens=32, use_cache=False, do_sample=False, stop_token_ids=[]))
    speedup = t_off.decode_latency_s / max(t_on.decode_latency_s, 1e-6)

    print(f"Context Length: 256 tokens | New Tokens: 32 tokens")
    print(f"Decode Time (Cache ON):   {t_on.decode_latency_s*1000:.2f} ms ({t_on.decode_throughput_tokens_per_s:.1f} tok/s)")
    print(f"Decode Time (Cache OFF):  {t_off.decode_latency_s*1000:.2f} ms ({t_off.decode_throughput_tokens_per_s:.1f} tok/s)")
    print(f"Speedup Factor:           {speedup:.2f}x faster with KV Cache!")
    print("\n" + "=" * 70)
    print("                    DEMONSTRATION COMPLETED")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
