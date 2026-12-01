import os
import sys

# Ensure repository root is on sys.path
repo_root = os.path.abspath("llm-reasoning-from-scratch")
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import torch
from src.model.transformer import TransformerLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.training.sft import parse_simple_yaml

def test_checkpoint():
    ckpt_path = os.path.join(repo_root, "checkpoints", "pretrain_M0_basemodels", "best_m0_500k_weights.pt")
    config_path = os.path.join(repo_root, "configs", "model.yaml")
    tok_path = os.path.join(repo_root, "artifacts", "tokenizer")

    print(f"[1/4] Checking file path: {ckpt_path}")
    assert os.path.exists(ckpt_path), f"File not found: {ckpt_path}"
    file_size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
    print(f"      -> File exists! Size: {file_size_mb:.2f} MB")

    print("[2/4] Loading checkpoint with PyTorch (CPU)...")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)
    print(f"      -> Checkpoint loaded! Total parameter tensors: {len(state_dict)}")

    print("[3/4] Initializing TransformerLM from configs/model.yaml and mapping weights...")
    cfg = parse_simple_yaml(config_path)
    model_cfg = cfg.get("model", {})
    rope_cfg = model_cfg.get("rope", {})
    rope_base = rope_cfg.get("base", 10000.0) if isinstance(rope_cfg, dict) else 10000.0

    model = TransformerLM(
        vocab_size=int(model_cfg.get("vocab_size", 8192)),
        d_model=int(model_cfg.get("d_model", 384)),
        n_layers=int(model_cfg.get("n_layers", 6)),
        n_heads=int(model_cfg.get("n_heads", 6)),
        head_dim=int(model_cfg.get("head_dim", 64)),
        intermediate_size=int(model_cfg.get("intermediate_size", 1024)),
        max_seq_len=int(model_cfg.get("max_seq_len", 2304)),
        norm_eps=float(model_cfg.get("norm_eps", 1e-5)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        rope_base=float(rope_base),
        weight_tying=bool(model_cfg.get("weight_tying", True)),
    )

    load_result = model.load_state_dict(state_dict, strict=True)
    print(f"      -> Trọng số khớp 100%! Missing keys: {len(load_result.missing_keys)}, Unexpected keys: {len(load_result.unexpected_keys)}")
    model.eval()

    print("[4/4] Loading Byte-Level BPE Tokenizer and running sample text generation...")
    from src.inference.engine import InferenceEngine, GenerationConfig
    tok = ByteLevelBPETokenizer.load(tok_path)
    engine = InferenceEngine(model=model, tokenizer=tok, device=torch.device("cpu"))
    
    prompt = "Once upon a time, there was a little"
    result = engine.generate(prompt, config=GenerationConfig(max_new_tokens=30, temperature=0.7, do_sample=True))

    print(f"      -> Prompt: \"{prompt}\"")
    print(f"      -> Generated text:\n\"\"\"\n{result.text}\n\"\"\"")
    print("\n=======================================================")
    print(">>> KẾT QUẢ: CHECKPOINT HOÀN TOÀN HỢP LỆ VÀ HOẠT ĐỘNG 100%! <<<")
    print("=======================================================")

if __name__ == "__main__":
    test_checkpoint()
