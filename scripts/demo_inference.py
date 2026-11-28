"""
Interactive Demonstration Script for Milestone 2:
1. PyTorch Transformer forward pass & parameter summary.
2. Load weights / checkpoint verification.
3. Autoregressive text generation (Greedy vs Temperature Sampling).
4. KV Cache ON vs OFF numerical equivalence check.
5. Quick latency comparison between Cache ON and OFF.
"""

import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import glob
import time
import torch

try:
    import yaml
except ImportError:
    yaml = None

from src.model.transformer import TransformerLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.training.checkpoint import CheckpointManager
from src.inference.engine import InferenceEngine, GenerationConfig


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

    # 2. Checkpoint Loading
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpts = glob.glob("checkpoints/pretrain/*.pt")
        if ckpts:
            ckpt_path = sorted(ckpts)[-1]

    print("\n--- 2. Checkpoint / Weights Loading ---")
    if ckpt_path and os.path.exists(ckpt_path):
        print(f"[*] Found checkpoint: {ckpt_path}")
        CheckpointManager.load_checkpoint(ckpt_path, model=model, device=device, restore_rng=False)
        print("[+] Checkpoint successfully loaded into model.")
    else:
        print("[!] No pre-trained checkpoint found; using randomly initialized weights for demonstration.")

    # 3. Load Tokenizer
    tokenizer = None
    if os.path.exists(args.tokenizer_dir):
        try:
            tokenizer = ByteLevelBPETokenizer.load(args.tokenizer_dir)
            print(f"[+] Loaded Byte-level BPE Tokenizer from {args.tokenizer_dir} (Vocab: {len(tokenizer)})")
        except Exception as e:
            print(f"[!] Warning: Tokenizer loading failed ({e}). Running with raw token IDs.")

    engine = InferenceEngine(model=model, tokenizer=tokenizer, device=device)

    # 4. Numerical Equivalence Verification
    print("\n--- 3. Numerical Equivalence Verification (Cache ON vs Cache OFF) ---")
    test_prompt = [10, 45, 128, 92, 500]
    cfg_on = GenerationConfig(max_new_tokens=16, use_cache=True, do_sample=False)
    cfg_off = GenerationConfig(max_new_tokens=16, use_cache=False, do_sample=False)

    res_on = engine.generate(test_prompt, config=cfg_on)
    res_off = engine.generate(test_prompt, config=cfg_off)

    print(f"Prompt IDs:               {test_prompt}")
    print(f"Generated (Cache ON):     {res_on.generated_ids}")
    print(f"Generated (Cache OFF):    {res_off.generated_ids}")
    match = (res_on.generated_ids == res_off.generated_ids)
    print(f"Equivalence Status:       {'[PASSED] 100% IDENTICAL' if match else '[FAILED] TOKENS DIFFER'}")

    # 5. Autoregressive Generation Demo
    print(f"\n--- 4. Autoregressive Generation Demo ---")
    print(f"Input Prompt: \"{args.prompt}\"")

    # A. Greedy Generation
    print("\n[A] Greedy Decoding (temperature=0.0, use_cache=True):")
    res_greedy = engine.generate(
        args.prompt,
        config=GenerationConfig(max_new_tokens=args.max_new_tokens, use_cache=True, do_sample=False),
    )
    if res_greedy.generated_text:
        print(f"Output: {res_greedy.generated_text}")
    print(
        f"[Stats] Generated {res_greedy.num_generated_tokens} tokens in {res_greedy.total_latency_s*1000:.1f}ms "
        f"({res_greedy.throughput_tokens_per_s:.1f} tok/s) | TPOT: {res_greedy.tpot_s*1000:.2f}ms"
    )

    # B. Temperature Sampling
    print("\n[B] Temperature Sampling (T=0.8, Top-p=0.95, seed=42, use_cache=True):")
    res_sample = engine.generate(
        args.prompt,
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
        f"({res_sample.throughput_tokens_per_s:.1f} tok/s) | TPOT: {res_sample.tpot_s*1000:.2f}ms"
    )

    # 6. Mini Latency Comparison
    print("\n--- 5. Quick Latency Comparison (Cache ON vs OFF) ---")
    long_prompt = [100] * 256  # 256-token prompt
    t_on = engine.generate(long_prompt, config=GenerationConfig(max_new_tokens=32, use_cache=True, do_sample=False))
    t_off = engine.generate(long_prompt, config=GenerationConfig(max_new_tokens=32, use_cache=False, do_sample=False))
    speedup = t_off.decode_latency_s / max(t_on.decode_latency_s, 1e-6)

    print(f"Context Length: 256 tokens | New Tokens: 32 tokens")
    print(f"Decode Time (Cache ON):   {t_on.decode_latency_s*1000:.2f} ms ({t_on.throughput_tokens_per_s:.1f} tok/s)")
    print(f"Decode Time (Cache OFF):  {t_off.decode_latency_s*1000:.2f} ms ({t_off.throughput_tokens_per_s:.1f} tok/s)")
    print(f"Speedup Factor:           {speedup:.2f}x faster with KV Cache!")
    print("\n" + "=" * 70)
    print("                    DEMONSTRATION COMPLETED")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
