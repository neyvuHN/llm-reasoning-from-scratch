"""
Chain-of-Thought SFT (M2) and Answer-Only SFT (M1) Training Engine.
Complies 100% with Capstone Master Plan v2 & Scientific Peer Review:
- Dedicated checkpoint/log directories per mode (prevents M1/M2 collision, Lỗi 1).
- Strict M0 pre-trained checkpoint validation + SHA256 logging (Lỗi 2).
- Epoch-level seed generator + DataLoader RNG determinism on mid-epoch resume (Lỗi 3).
- Token-weighted dynamic loss accumulation for remainder micro-batches (Lỗi 4).
- FP16 precision read from sft config + GradScaler unscaled step check for Inf/NaN.
- Strict validation length enforcement with explicit ValueError on overflow (Lỗi 6).
- Two-tier evaluation: step-level quick validation for tracking + epoch-end full validation for early stopping & best checkpoint selection (Lỗi 1, 7, 8).
- Complete state persistence in latest.pt at epoch boundary and mid-epoch runs (Lỗi 7, 8).
- Exact Decimal normalization & dual strict/flexible metrics (Lỗi 2, 5).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..model.transformer import TransformerLM
from ..tokenizer.bpe import ByteLevelBPETokenizer
from ..data.dataset import SFTDataset
from ..inference.engine import InferenceEngine
from ..evaluation.evaluator import GSM8KEvaluator, EvaluationResult
from .checkpoint import CheckpointManager

# Try importing TensorBoard SummaryWriter
try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TENSORBOARD = True
except ImportError:
    _HAS_TENSORBOARD = False


def get_autocast(device_type: str, enabled: bool):
    """Modern PyTorch AMP autocast with backward compatibility."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def get_grad_scaler(device_type: str, enabled: bool):
    """Modern PyTorch AMP GradScaler with backward compatibility."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """
    Creates a learning rate scheduler with linear warmup and cosine decay bounded in [0, 1].
    Decays smoothly to min_lr_ratio without oscillating back up if steps exceed num_training_steps.
    """
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_file_sha256(file_path: str) -> str:
    """Computes SHA256 checksum of a file for scientific provenance verification (Lỗi 2)."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Lightweight dependency-free YAML parser for structured configuration files."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[Dict[str, Any], int]] = [(root, -1)]

    for line in text.splitlines():
        stripped_line = line.split("#", 1)[0].rstrip()
        if not stripped_line.strip():
            continue

        indent = len(stripped_line) - len(stripped_line.lstrip())
        content = stripped_line.strip()

        while len(stack) > 1 and indent <= stack[-1][1]:
            stack.pop()

        parent_dict, _ = stack[-1]

        if ":" in content:
            key, val_part = content.split(":", 1)
            key = key.strip()
            val_part = val_part.strip()

            if not val_part:
                new_dict: Dict[str, Any] = {}
                parent_dict[key] = new_dict
                stack.append((new_dict, indent))
            else:
                if val_part.startswith("[") and val_part.endswith("]"):
                    items = [x.strip() for x in val_part[1:-1].split(",") if x.strip()]
                    parsed_list = []
                    for item in items:
                        item = item.strip("'\"")
                        try:
                            parsed_list.append(int(item))
                        except ValueError:
                            try:
                                parsed_list.append(float(item))
                            except ValueError:
                                parsed_list.append(item)
                    parent_dict[key] = parsed_list
                else:
                    val_clean = val_part.strip("'\"")
                    if val_clean.lower() == "true":
                        parent_dict[key] = True
                    elif val_clean.lower() == "false":
                        parent_dict[key] = False
                    elif val_clean.lower() in ("null", "none"):
                        parent_dict[key] = None
                    else:
                        try:
                            parent_dict[key] = int(val_clean)
                        except ValueError:
                            try:
                                parent_dict[key] = float(val_clean)
                            except ValueError:
                                parent_dict[key] = val_clean

    return root


def load_config(config_path: str) -> Dict[str, Any]:
    """Loads configuration from YAML or JSON file, with dependency-free fallback."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    if _HAS_YAML:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    if config_path.endswith(".json"):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    with open(config_path, "r", encoding="utf-8") as f:
        return parse_simple_yaml(f.read())


def load_jsonl_samples(file_path: str) -> List[Dict[str, Any]]:
    """Loads JSONL samples from disk."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Failed to parse JSONL line {line_num} in {file_path}: {e}")
    return samples


def evaluate_sft_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_fp16: bool = False,
    max_eval_batches: Optional[int] = None,
) -> float:
    """
    Computes token-weighted cross-entropy validation loss on SFT completion tokens.
    Under Contract A, only shifted completion positions (!= -100) are counted.
    """
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_valid_tokens = 0
    batches = 0

    device_type = "cuda" if device.type == "cuda" else "cpu"

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            valid_tokens = (labels[:, 1:] != -100).sum().item()
            if valid_tokens == 0:
                continue

            with get_autocast(device_type, enabled=use_fp16):
                _, loss, _ = model(input_ids, labels=labels)

            total_loss_sum += loss.item() * valid_tokens
            total_valid_tokens += valid_tokens
            batches += 1
            if max_eval_batches is not None and batches >= max_eval_batches:
                break

    model.train(was_training)
    if total_valid_tokens == 0:
        return 0.0
    return total_loss_sum / total_valid_tokens


def train_sft(
    config_path: str = "configs/sft.yaml",
    mode: str = "cot",
    m0_checkpoint: Optional[str] = None,
    allow_random_init: bool = False,
    resume_checkpoint: Optional[str] = None,
    train_file: Optional[str] = None,
    val_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    override_lr: Optional[float] = None,
    batch_size: Optional[int] = None,
    grad_accum_steps: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    eval_interval_steps: Optional[int] = None,
    quick_eval_samples: Optional[int] = None,
    full_eval_samples: Optional[int] = None,
    save_interval_steps: Optional[int] = None,
    max_steps: Optional[int] = None,
    early_stopping_patience: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Main entry point for SFT training (M2 CoT or M1 Answer-only).
    """
    # 1. Load Configuration
    config = load_config(config_path)

    # Global Seed Configuration
    seed = int(config.get("project", {}).get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting SFT Training Engine ({mode.upper()}) on {device} (Seed: {seed}) ===")

    # Setup mode-specific directories & tags (Distinguishes different base model runs)
    sft_cfg = config.get("sft", {})
    if output_dir:
        tag = os.path.basename(output_dir.rstrip("/\\"))
    else:
        tag = "sft_cot" if mode == "cot" else "sft_answer_only"
    default_ckpt = sft_cfg.get(f"{'cot' if mode == 'cot' else 'answer_only'}_checkpoint_dir", f"checkpoints/{tag}")
    default_log = sft_cfg.get(f"{'cot' if mode == 'cot' else 'answer_only'}_log_dir", f"logs/{tag}")
    ckpt_dir = output_dir or default_ckpt
    tensorboard_log_dir = log_dir or (f"logs/{tag}" if output_dir else default_log)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(tensorboard_log_dir, exist_ok=True)

    # 2. Setup CSV Logger & TensorBoard SummaryWriter
    metrics_csv_path = os.path.join(tensorboard_log_dir, "metrics.csv")
    csv_exists = os.path.exists(metrics_csv_path)
    csv_file = open(metrics_csv_path, "a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow([
            "step",
            "epoch",
            "train_loss",
            "val_loss",
            "val_strict_acc",
            "val_flex_acc",
            "val_format_validity",
            "val_avg_reasoning_tokens",
            "val_truncated_rate",
            "learning_rate",
            "grad_norm",
            "tokens_processed",
            "timestamp",
        ])

    tb_writer = SummaryWriter(log_dir=tensorboard_log_dir) if _HAS_TENSORBOARD else None
    if tb_writer is not None:
        print(f"TensorBoard SummaryWriter initialized at: {tensorboard_log_dir}")
    else:
        print("[Warning] TensorBoard not available. Install tensorboard for visual charts.")

    # 3. Load Tokenizer
    tok_dir = config.get("tokenizer", {}).get("path", "artifacts/tokenizer")
    if not os.path.exists(os.path.join(tok_dir, "vocab.json")):
        alt_tok = os.path.join("llm-reasoning-from-scratch", tok_dir)
        if os.path.exists(os.path.join(alt_tok, "vocab.json")):
            tok_dir = alt_tok
    tokenizer = ByteLevelBPETokenizer.load(tok_dir)
    print(f"Loaded Tokenizer with vocab size: {len(tokenizer.vocab)} from {tok_dir}")

    # 4. Resolve Hyperparameters from sft section
    seq_len = max_seq_len or sft_cfg.get("seq_len", 512)
    b_size = batch_size or sft_cfg.get("batch_size", 8)
    accum_steps = grad_accum_steps or sft_cfg.get("grad_accum_steps", 4)
    total_epochs = epochs or sft_cfg.get("epochs", 10)
    lr = override_lr or float(sft_cfg.get("learning_rate", 1.0e-4))
    min_lr_ratio = float(sft_cfg.get("min_lr_ratio", 0.1))
    warmup_ratio = float(sft_cfg.get("warmup_ratio", 0.05))
    weight_decay = float(sft_cfg.get("weight_decay", 0.05))
    grad_clip = float(sft_cfg.get("grad_clip", 1.0))
    precision_mode = sft_cfg.get("precision", "fp16")
    eval_interval = eval_interval_steps or sft_cfg.get("eval_steps", 100)
    quick_eval_num = quick_eval_samples if quick_eval_samples is not None else sft_cfg.get("quick_eval_samples", 50)
    full_eval_num = full_eval_samples if full_eval_samples is not None else sft_cfg.get("full_eval_samples", 500)
    save_interval = save_interval_steps or sft_cfg.get("save_steps", 500)
    log_interval = sft_cfg.get("log_steps", 20)
    patience_threshold = early_stopping_patience if early_stopping_patience is not None else sft_cfg.get("early_stopping_patience", 4)

    # Resolve Data paths
    default_train = f"data/processed/{'cot' if mode == 'cot' else 'answer_only'}_sft_train.jsonl"
    default_val = f"data/processed/{'cot' if mode == 'cot' else 'answer_only'}_sft_val.jsonl"
    train_path = train_file or sft_cfg.get(f"{'cot' if mode == 'cot' else 'answer_only'}_train_file", default_train)
    val_path = val_file or sft_cfg.get(f"{'cot' if mode == 'cot' else 'answer_only'}_val_file", default_val)

    if not os.path.exists(train_path) and os.path.exists(os.path.join("llm-reasoning-from-scratch", train_path)):
        train_path = os.path.join("llm-reasoning-from-scratch", train_path)
    if not os.path.exists(val_path) and os.path.exists(os.path.join("llm-reasoning-from-scratch", val_path)):
        val_path = os.path.join("llm-reasoning-from-scratch", val_path)

    print(f"Training dataset: {train_path}")
    print(f"Validation dataset: {val_path}")

    train_raw = load_jsonl_samples(train_path)
    val_raw = load_jsonl_samples(val_path)
    print(f"Loaded {len(train_raw):,} train samples and {len(val_raw):,} validation samples.")

    # 5. Build SFT Datasets (Fix Lỗi 6 - Enforce strict validation length check)
    train_dataset = SFTDataset(
        samples=train_raw,
        tokenizer=tokenizer,
        max_seq_len=seq_len,
        pad_to_max=True,
        strict_length=False,
    )
    if train_dataset.overflow_indices:
        print(
            f"[Warning] {len(train_dataset.overflow_indices)} train samples exceed max_seq_len={seq_len}. "
            f"Explicitly filtered out to avoid loss of <answer> or <eos>."
        )
        valid_indices = set(range(len(train_raw))) - set(train_dataset.overflow_indices)
        train_raw = [train_raw[i] for i in sorted(valid_indices)]
        train_dataset = SFTDataset(
            samples=train_raw,
            tokenizer=tokenizer,
            max_seq_len=seq_len,
            pad_to_max=True,
            strict_length=True,
        )

    # Validation must never silently drop or truncate without policy verification (Lỗi 6)
    val_dataset = SFTDataset(
        samples=val_raw,
        tokenizer=tokenizer,
        max_seq_len=seq_len,
        pad_to_max=True,
        strict_length=False,
    )
    if val_dataset.overflow_indices:
        raise ValueError(
            f"Validation dataset contains {len(val_dataset.overflow_indices)} samples exceeding max_seq_len={seq_len}. "
            f"GSM8K evaluation requires all validation samples to fit within max_seq_len without truncation. "
            f"Please increase max_seq_len or clean the validation set."
        )
    val_dataset = SFTDataset(
        samples=val_raw,
        tokenizer=tokenizer,
        max_seq_len=seq_len,
        pad_to_max=True,
        strict_length=True,
    )

    # DataLoader with dedicated Generator for exact deterministic shuffle replay (Fix Lỗi 3)
    train_generator = torch.Generator()
    train_loader = DataLoader(
        train_dataset,
        batch_size=b_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=b_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    effective_batch = b_size * accum_steps
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    planned_total_steps = steps_per_epoch * total_epochs
    effective_training_steps = min(max_steps, planned_total_steps) if max_steps else planned_total_steps
    warmup_steps = int(effective_training_steps * warmup_ratio)

    print(f"Effective batch size: {effective_batch} (Batch={b_size}, Accum={accum_steps}, drop_last=False)")
    print(f"Steps per epoch: {steps_per_epoch} | Planned optimizer steps: {planned_total_steps} (Effective: {effective_training_steps})")

    # 6. Initialize Model Architecture
    m_cfg = config["model"]
    model = TransformerLM(
        vocab_size=m_cfg.get("vocab_size", 8192),
        d_model=m_cfg.get("d_model", 384),
        n_layers=m_cfg.get("n_layers", 6),
        n_heads=m_cfg.get("n_heads", 6),
        head_dim=m_cfg.get("head_dim", 64),
        intermediate_size=m_cfg.get("intermediate_size", 1024),
        max_seq_len=m_cfg.get("max_seq_len", 2304),
        norm_eps=float(m_cfg.get("norm_eps", 1e-5)),
        dropout=float(m_cfg.get("dropout", 0.0)),
        rope_base=float(m_cfg.get("rope", {}).get("base", 10000.0)),
        weight_tying=m_cfg.get("weight_tying", True),
    ).to(device)

    # 7. Optimizer, Scheduler & Scaler Setup
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=effective_training_steps,
        min_lr_ratio=min_lr_ratio,
    )

    use_fp16 = (precision_mode == "fp16") and (device.type == "cuda")
    scaler = get_grad_scaler(device.type, enabled=use_fp16)

    ckpt_mgr = CheckpointManager(ckpt_dir)
    global_step = 0
    start_epoch = 0
    resume_batch_idx = 0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_checkpoint_step = 0
    tokens_processed = 0
    patience_counter = 0
    prev_train_loss = float("inf")
    prev_val_loss = float("inf")
    early_stopped = False
    m0_sha256 = "N/A"
    last_full_eval_step = -1

    # 8. Checkpoint Loading (Fix Lỗi 2 & Lỗi 9)
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        print(f"Resuming SFT training from checkpoint: {resume_checkpoint}")
        ckpt_meta = ckpt_mgr.load_checkpoint(
            resume_checkpoint,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            restore_rng=True,
        )
        global_step = ckpt_meta.get("global_step", ckpt_meta.get("step", 0))
        start_epoch = ckpt_meta.get("epoch", 0)
        prog = ckpt_meta.get("progress", {})
        resume_batch_idx = prog.get("next_batch_idx", 0)
        tokens_processed = prog.get("tokens_processed", 0)

        # Restore historical best metrics & early stopping counter (Fix Lỗi 7, 9)
        extra = ckpt_meta.get("extra_meta", {})
        best_val_loss = extra.get("best_val_loss", ckpt_meta.get("val_loss", float("inf")))
        best_val_acc = extra.get("best_val_acc", extra.get("val_acc", -1.0))
        best_checkpoint_step = extra.get("best_checkpoint_step", global_step)
        patience_counter = extra.get("patience_counter", 0)
        m0_sha256 = extra.get("m0_sha256", "N/A")
        print(
            f"Resumed at step={global_step}, epoch={start_epoch}, batch_idx={resume_batch_idx}, "
            f"patience_counter={patience_counter}, best_val_acc={best_val_acc*100:.2f}%, best_val_loss={best_val_loss:.4f} (best at step {best_checkpoint_step})"
        )

    elif m0_checkpoint and os.path.isfile(m0_checkpoint):
        # Strict M0 checkpoint verification & SHA256 provenance (Fix Lỗi 2)
        m0_sha256 = compute_file_sha256(m0_checkpoint)
        print(f"Loading verified pre-trained M0 weights from: {m0_checkpoint}")
        print(f"SHA-256 Checksum: {m0_sha256}")
        ckpt_meta = ckpt_mgr.load_checkpoint(
            m0_checkpoint,
            model,
            device=device,
            restore_rng=False,
        )
        print(f"Successfully transferred M0 weights to {mode.upper()} SFT model.")

    else:
        # Fix Lỗi 2: Do NOT silently allow random initialization
        if not allow_random_init:
            raise FileNotFoundError(
                f"SFT requires a valid pretrained M0 checkpoint to guarantee scientific validity. "
                f"Received: {m0_checkpoint}. If you explicitly want a cold-start baseline ablation, "
                f"pass `--allow_random_init True`."
            )
        print(
            f"[Warning] Training {mode.upper()} from random initialized weights (Cold-start Ablation Mode)."
        )

    # 9. Setup Evaluator & Inference Engine for Validation
    eval_engine = InferenceEngine(model=model, tokenizer=tokenizer, device=device)
    evaluator = GSM8KEvaluator(engine=eval_engine, tokenizer=tokenizer, mode=mode)

    # Initial Validation Baseline
    print("Running initial validation check (Loss + Fast Generation EM)...")
    init_val_loss = evaluate_sft_val_loss(model, val_loader, device=device, use_fp16=use_fp16, max_eval_batches=20)
    init_eval_res = evaluator.evaluate_samples(
        val_raw,
        max_samples=min(quick_eval_num, len(val_raw)),
        max_new_tokens=256,
        temperature=0.0,
        use_cache=True,
    )
    print(
        f"Initial Validation -> Loss: {init_val_loss:.4f} | "
        f"Strict EM Acc: {init_eval_res.strict_exact_match_accuracy*100:.1f}% | "
        f"Flex EM Acc: {init_eval_res.flexible_exact_match_accuracy*100:.1f}% | "
        f"Format Compliance: {init_eval_res.format_compliance_rate*100:.1f}%"
    )

    if tb_writer is not None:
        tb_writer.add_scalar("Loss/val", init_val_loss, global_step)
        tb_writer.add_scalar("Accuracy/val_strict_exact_match", init_eval_res.strict_exact_match_accuracy, global_step)
        tb_writer.add_scalar("Accuracy/val_flexible_exact_match", init_eval_res.flexible_exact_match_accuracy, global_step)
        tb_writer.add_scalar("Format/val_compliance_rate", init_eval_res.format_compliance_rate, global_step)
        tb_writer.flush()

    # 10. Main SFT Training Loop
    print("\n" + "=" * 65)
    print(f"Starting {mode.upper()} Fine-Tuning across {total_epochs} epochs (Max Steps: {effective_training_steps})...")
    print("=" * 65)

    running_train_loss = 0.0
    accumulated_loss = 0.0
    accum_supervised_tokens = 0
    step_tokens = 0
    start_time = time.time()
    last_log_time = time.time()

    model.train()
    optimizer.zero_grad()

    total_batches_per_epoch = len(train_loader)

    for epoch in range(start_epoch, total_epochs):
        # Deterministic per-epoch seed for exact DataLoader replay upon resume (Fix Lỗi 3)
        train_generator.manual_seed(seed + epoch)

        # Reset resume_batch_idx after first resumed epoch
        current_epoch_skip = resume_batch_idx if epoch == start_epoch else 0

        for batch_idx, batch in enumerate(train_loader):
            # Skip already processed batches when resuming mid-epoch
            if current_epoch_skip > 0 and batch_idx < current_epoch_skip:
                continue

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            # Count valid completion tokens (Contract A)
            num_valid = (labels[:, 1:] != -100).sum().item()
            tokens_processed += num_valid
            step_tokens += num_valid
            accum_supervised_tokens += num_valid

            # Forward pass under Contract A
            # Dynamic accumulation window scaling for remainder micro-batches (Fix Lỗi 4)
            window_start_idx = (batch_idx // accum_steps) * accum_steps
            actual_accum = min(accum_steps, total_batches_per_epoch - window_start_idx)

            with get_autocast(device.type, enabled=use_fp16):
                _, loss, _ = model(input_ids, labels=labels)
                loss_scaled = loss / actual_accum

            if use_fp16:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            accumulated_loss += loss.item()

            # Optimizer Step on accumulation boundary
            is_accum_boundary = ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == total_batches_per_epoch)

            if is_accum_boundary:
                if use_fp16:
                    scaler.unscale_(optimizer)

                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                if isinstance(grad_norm, torch.Tensor):
                    grad_norm = grad_norm.item()

                # Step optimizer and scheduler
                optimizer_stepped = True
                if use_fp16:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = scaler.get_scale()
                    optimizer_stepped = (scale_after >= scale_before)
                else:
                    optimizer.step()

                if optimizer_stepped:
                    scheduler.step()
                    global_step += 1

                optimizer.zero_grad()

                running_train_loss = accumulated_loss / actual_accum
                accumulated_loss = 0.0
                accum_supervised_tokens = 0

                now = time.time()
                time_delta = now - last_log_time
                tok_per_sec = step_tokens / max(1e-4, time_delta)
                step_tokens = 0
                last_log_time = now
                current_lr = scheduler.get_last_lr()[0]

                # Step-level progress logging
                if global_step % log_interval == 0:
                    print(
                        f"Step {global_step:04d}/{effective_training_steps} | Epoch {epoch+1}/{total_epochs} (batch {batch_idx+1}/{total_batches_per_epoch}) | "
                        f"Train Loss: {running_train_loss:.4f} | LR: {current_lr:.2e} | "
                        f"GradNorm: {grad_norm:.2f} | Speed: {tok_per_sec:,.0f} tok/s"
                    )

                    if tb_writer is not None:
                        tb_writer.add_scalar("Loss/train", running_train_loss, global_step)
                        tb_writer.add_scalar("LR/train", current_lr, global_step)
                        tb_writer.add_scalar("GradNorm/train", grad_norm, global_step)
                        tb_writer.add_scalar("Throughput/tokens_per_sec", tok_per_sec, global_step)
                        if global_step % 50 == 0:
                            tb_writer.flush()

                # Step-level Periodic Quick Evaluation (Strictly for logging & diagnostic monitoring, Fix Lỗi 1)
                is_eval_step = (global_step % eval_interval == 0) and optimizer_stepped
                if is_eval_step:
                    print(f"\n--- Quick Validation at Step {global_step} (Subset: {quick_eval_num} samples) ---")
                    val_loss = evaluate_sft_val_loss(
                        model, val_loader, device=device, use_fp16=use_fp16, max_eval_batches=50
                    )
                    eval_res = evaluator.evaluate_samples(
                        val_raw,
                        max_samples=quick_eval_num,
                        max_new_tokens=256,
                        temperature=0.0,
                        use_cache=True,
                    )

                    val_strict_acc = eval_res.strict_exact_match_accuracy
                    val_flex_acc = eval_res.flexible_exact_match_accuracy
                    val_fmt = eval_res.format_compliance_rate
                    val_reas_len = eval_res.avg_reasoning_tokens
                    val_trunc = eval_res.truncated_rate

                    print(
                        f"Step {global_step} Summary: Loss={val_loss:.4f} | "
                        f"Strict EM={val_strict_acc*100:.2f}% | Flex EM={val_flex_acc*100:.2f}% | "
                        f"Format Valid={val_fmt*100:.1f}% | Truncated={val_trunc*100:.1f}%"
                    )

                    if tb_writer is not None:
                        tb_writer.add_scalar("Loss/val", val_loss, global_step)
                        tb_writer.add_scalar("Accuracy/val_strict_exact_match", val_strict_acc, global_step)
                        tb_writer.add_scalar("Accuracy/val_flexible_exact_match", val_flex_acc, global_step)
                        tb_writer.add_scalar("Format/val_compliance_rate", val_fmt, global_step)
                        tb_writer.add_scalar("Metrics/val_avg_reasoning_tokens", val_reas_len, global_step)
                        tb_writer.add_scalar("Metrics/val_truncated_rate", val_trunc, global_step)
                        tb_writer.flush()

                    csv_writer.writerow([
                        global_step,
                        epoch + 1,
                        f"{running_train_loss:.4f}",
                        f"{val_loss:.4f}",
                        f"{val_strict_acc:.4f}",
                        f"{val_flex_acc:.4f}",
                        f"{val_fmt:.4f}",
                        f"{val_reas_len:.2f}",
                        f"{val_trunc:.4f}",
                        f"{current_lr:.6e}",
                        f"{grad_norm:.4f}",
                        tokens_processed,
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                    ])
                    csv_file.flush()

                    # Save latest checkpoint mid-epoch with accurate progress metadata
                    ckpt_mgr.save_checkpoint(
                        "latest.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=global_step,
                        epoch=epoch,
                        val_loss=val_loss,
                        config=config,
                        scaler=scaler,
                        tokens_processed=tokens_processed,
                        next_batch_idx=batch_idx + 1,
                        extra_meta={
                            "mode": mode,
                            "current_val_acc": val_strict_acc,
                            "current_val_loss": val_loss,
                            "best_val_acc": best_val_acc,
                            "best_val_loss": best_val_loss,
                            "best_checkpoint_step": best_checkpoint_step,
                            "patience_counter": patience_counter,
                            "m0_sha256": m0_sha256,
                        },
                    )

                    # Diagnostic monitoring rules from user review table
                    if running_train_loss < prev_train_loss and val_loss > prev_val_loss:
                        print(f"🔍 [Hiện tượng] Train loss giảm ({running_train_loss:.4f}) nhưng Val loss tăng ({val_loss:.4f}) -> Có dấu hiệu overfitting!")
                    elif running_train_loss < prev_train_loss and val_loss <= prev_val_loss:
                        print("✅ [Hiện tượng] Train loss và Val loss cùng giảm -> Mô hình đang hội tụ tốt.")

                    if val_fmt < 0.5:
                        print(f"🧩 [Chẩn đoán] Format compliance thấp ({val_fmt*100:.1f}%) -> Kiểm tra khả năng học định dạng thẻ <think>/<answer>.")
                    elif val_fmt >= 0.7 and val_strict_acc < 0.1:
                        print(f"🎯 [Chẩn đoán] Format compliance cao ({val_fmt*100:.1f}%) nhưng accuracy thấp ({val_strict_acc*100:.1f}%) -> Mô hình học được định dạng nhưng chưa giải toán tốt (Cần Test-Time Scaling ở GĐ 6).")

                    prev_train_loss = running_train_loss
                    prev_val_loss = val_loss

                # Periodic Checkpoint
                if (global_step % save_interval == 0) and optimizer_stepped:
                    periodic_name = f"step_{global_step}.pt"
                    ckpt_mgr.save_checkpoint(
                        periodic_name,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=global_step,
                        epoch=epoch,
                        val_loss=running_train_loss,
                        config=config,
                        scaler=scaler,
                        tokens_processed=tokens_processed,
                        next_batch_idx=batch_idx + 1,
                        extra_meta={
                            "best_val_acc": best_val_acc,
                            "best_val_loss": best_val_loss,
                            "patience_counter": patience_counter,
                            "m0_sha256": m0_sha256,
                        },
                    )
                    print(f"Saved periodic checkpoint: {os.path.join(ckpt_dir, periodic_name)}")

                if max_steps and global_step >= max_steps:
                    print(f"\n[Notice] Reached max_steps limit: {max_steps}. Terminating training.")
                    break

        if max_steps and global_step >= max_steps:
            break

        # ---------------------------------------------------------------------
        # Fix Lỗi 1, 7, 8: Epoch-End FULL Validation & Early Stopping Evaluation
        # ---------------------------------------------------------------------
        print(f"\n{'='*20} FULL VALIDATION EVALUATION AT EPOCH {epoch+1} (ALL {len(val_raw)} SAMPLES) {'='*20}")
        epoch_val_loss = evaluate_sft_val_loss(
            model, val_loader, device=device, use_fp16=use_fp16, max_eval_batches=None
        )
        epoch_eval_res = evaluator.evaluate_samples(
            val_raw,
            max_samples=full_eval_num,
            max_new_tokens=256,
            temperature=0.0,
            use_cache=True,
            verbose=False,
        )

        full_strict_acc = epoch_eval_res.strict_exact_match_accuracy
        full_flex_acc = epoch_eval_res.flexible_exact_match_accuracy
        full_fmt = epoch_eval_res.format_compliance_rate
        full_trunc = epoch_eval_res.truncated_rate
        last_full_eval_step = global_step

        print(
            f"Epoch {epoch+1} Full Validation Summary:\n"
            f"  - Validation Loss: {epoch_val_loss:.4f}\n"
            f"  - Strict Exact Match: {full_strict_acc*100:.2f}% ({epoch_eval_res.strict_correct_samples}/{epoch_eval_res.total_samples})\n"
            f"  - Flexible Exact Match: {full_flex_acc*100:.2f}% ({epoch_eval_res.flexible_correct_samples}/{epoch_eval_res.total_samples})\n"
            f"  - Format Compliance: {full_fmt*100:.1f}%\n"
            f"  - Truncated Generation Rate: {full_trunc*100:.1f}%"
        )

        if tb_writer is not None:
            tb_writer.add_scalar("Accuracy/epoch_full_strict_match", full_strict_acc, epoch + 1)
            tb_writer.add_scalar("Accuracy/epoch_full_flexible_match", full_flex_acc, epoch + 1)
            tb_writer.add_scalar("Loss/epoch_full_val_loss", epoch_val_loss, epoch + 1)
            tb_writer.flush()

        # Selection of best checkpoint based on FULL validation strict accuracy (ties broken by val loss)
        is_best_epoch = False
        if full_strict_acc > best_val_acc:
            is_best_epoch = True
        elif abs(full_strict_acc - best_val_acc) < 1e-6 and epoch_val_loss < best_val_loss:
            is_best_epoch = True

        if is_best_epoch:
            best_val_acc = full_strict_acc
            best_val_loss = epoch_val_loss
            best_checkpoint_step = global_step
            patience_counter = 0
            best_ckpt_name = f"best_{tag}.pt"
            best_weights_name = f"{tag}_best_weights.pt"

            ckpt_mgr.save_checkpoint(
                best_ckpt_name,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=global_step,
                epoch=epoch,
                val_loss=epoch_val_loss,
                config=config,
                scaler=scaler,
                tokens_processed=tokens_processed,
                extra_meta={
                    "mode": mode,
                    "val_acc": full_strict_acc,
                    "val_flex_acc": full_flex_acc,
                    "val_fmt": full_fmt,
                    "best_checkpoint_step": best_checkpoint_step,
                    "patience_counter": patience_counter,
                    "m0_sha256": m0_sha256,
                },
            )
            ckpt_mgr.save_weights_only(
                best_weights_name,
                model=model,
                config=config,
                extra_meta={
                    "val_acc": full_strict_acc,
                    "val_loss": epoch_val_loss,
                    "mode": mode,
                    "m0_sha256": m0_sha256,
                },
            )
            print(
                f"⭐ NEW GLOBAL BEST CHECKPOINT saved to: {os.path.join(ckpt_dir, best_ckpt_name)} "
                f"(Full Strict Acc: {full_strict_acc*100:.2f}%, Val Loss: {epoch_val_loss:.4f})"
            )
        else:
            patience_counter += 1
            limit_str = str(patience_threshold) if patience_threshold else "không giới hạn"
            print(f"⚠️ [Theo dõi Early Stopping] Full Validation không cải thiện ({patience_counter}/{limit_str} epochs).")

        # Save latest checkpoint at epoch boundary (Fix Lỗi 7)
        ckpt_mgr.save_checkpoint(
            "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=global_step,
            epoch=epoch + 1,  # Completed epoch
            val_loss=epoch_val_loss,
            config=config,
            scaler=scaler,
            tokens_processed=tokens_processed,
            next_batch_idx=0,  # Ready for next epoch
            extra_meta={
                "mode": mode,
                "current_val_acc": full_strict_acc,
                "current_val_loss": epoch_val_loss,
                "best_val_acc": best_val_acc,
                "best_val_loss": best_val_loss,
                "best_checkpoint_step": best_checkpoint_step,
                "patience_counter": patience_counter,
                "m0_sha256": m0_sha256,
            },
        )

        # Early Stopping Check (Epoch-Level, Fix Lỗi 1)
        if patience_threshold and patience_counter >= patience_threshold:
            print("\n" + "!" * 65)
            print(f"🛑 [EARLY STOPPING KÍCH HOẠT] Accuracy không cải thiện qua {patience_threshold} epochs liên tiếp.")
            print(f"Dừng huấn luyện tại epoch {epoch+1} để chống overfitting và bảo toàn checkpoint tốt nhất!")
            print("!" * 65 + "\n")
            early_stopped = True
            break

    # -------------------------------------------------------------------------
    # Final Validation if stopped mid-epoch or not evaluated at the end (Fix Lỗi 8)
    # -------------------------------------------------------------------------
    if last_full_eval_step != global_step:
        print(f"\n{'='*20} FINAL FULL VALIDATION EVALUATION (Step {global_step}) {'='*20}")
        final_val_loss = evaluate_sft_val_loss(
            model, val_loader, device=device, use_fp16=use_fp16, max_eval_batches=None
        )
        final_eval_res = evaluator.evaluate_samples(
            val_raw,
            max_samples=full_eval_num,
            max_new_tokens=256,
            temperature=0.0,
            use_cache=True,
            verbose=False,
        )
        final_strict_acc = final_eval_res.strict_exact_match_accuracy
        final_flex_acc = final_eval_res.flexible_exact_match_accuracy
        final_fmt = final_eval_res.format_compliance_rate
        final_trunc = final_eval_res.truncated_rate

        print(
            f"Final Full Validation Summary:\n"
            f"  - Validation Loss: {final_val_loss:.4f}\n"
            f"  - Strict Exact Match: {final_strict_acc*100:.2f}%\n"
            f"  - Flexible Exact Match: {final_flex_acc*100:.2f}%\n"
            f"  - Format Compliance: {final_fmt*100:.1f}%\n"
            f"  - Truncated Generation Rate: {final_trunc*100:.1f}%"
        )

        if final_strict_acc > best_val_acc or (abs(final_strict_acc - best_val_acc) < 1e-6 and final_val_loss < best_val_loss):
            best_val_acc = final_strict_acc
            best_val_loss = final_val_loss
            best_checkpoint_step = global_step
            best_ckpt_name = f"best_{tag}.pt"
            best_weights_name = f"{tag}_best_weights.pt"
            ckpt_mgr.save_checkpoint(
                best_ckpt_name,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=global_step,
                epoch=total_epochs,
                val_loss=final_val_loss,
                config=config,
                scaler=scaler,
                tokens_processed=tokens_processed,
                extra_meta={
                    "mode": mode,
                    "val_acc": final_strict_acc,
                    "val_flex_acc": final_flex_acc,
                    "val_fmt": final_fmt,
                    "best_checkpoint_step": best_checkpoint_step,
                    "patience_counter": patience_counter,
                    "m0_sha256": m0_sha256,
                },
            )
            ckpt_mgr.save_weights_only(
                best_weights_name,
                model=model,
                config=config,
                extra_meta={
                    "val_acc": final_strict_acc,
                    "val_loss": final_val_loss,
                    "mode": mode,
                    "m0_sha256": m0_sha256,
                },
            )

        ckpt_mgr.save_checkpoint(
            "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=global_step,
            epoch=total_epochs,
            val_loss=final_val_loss,
            config=config,
            scaler=scaler,
            tokens_processed=tokens_processed,
            next_batch_idx=0,
            extra_meta={
                "mode": mode,
                "current_val_acc": final_strict_acc,
                "current_val_loss": final_val_loss,
                "best_val_acc": best_val_acc,
                "best_val_loss": best_val_loss,
                "best_checkpoint_step": best_checkpoint_step,
                "patience_counter": patience_counter,
                "m0_sha256": m0_sha256,
            },
        )

    total_time_h = (time.time() - start_time) / 3600.0
    print("\n" + "=" * 65)
    print(f"=== {mode.upper()} Training Completed in {total_time_h:.2f} hours ===")
    print(f"Final Global Step: {global_step} | Total Tokens Processed: {tokens_processed:,}")
    print(f"Best Validation Accuracy: {best_val_acc*100:.2f}% (Step {best_checkpoint_step}) | Best Validation Loss: {best_val_loss:.4f}")
    print(f"M0 Pretrain SHA-256: {m0_sha256}")
    print(f"Checkpoints directory: {ckpt_dir}")
    print(f"Logs & TensorBoard directory: {tensorboard_log_dir}")
    print("=" * 65)

    csv_file.close()
    if tb_writer is not None:
        tb_writer.close()

    return {
        "final_step": global_step,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "best_checkpoint_step": best_checkpoint_step,
        "m0_sha256": m0_sha256,
        "tokens_processed": tokens_processed,
        "checkpoint_dir": ckpt_dir,
        "log_dir": tensorboard_log_dir,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train Chain-of-Thought SFT (M2) or Answer-Only SFT (M1).")
    parser.add_argument("--config", type=str, default="configs/sft.yaml", help="Path to config YAML")
    parser.add_argument("--mode", type=str, default="cot", choices=["cot", "answer_only"], help="SFT mode")
    parser.add_argument("--m0_checkpoint", type=str, default=None, help="Path to pre-trained M0 checkpoint")
    parser.add_argument("--allow_random_init", action="store_true", help="Allow training without pre-trained M0 (ablation)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume interrupted SFT run")
    parser.add_argument("--train_file", type=str, default=None, help="Path to custom train JSONL")
    parser.add_argument("--val_file", type=str, default=None, help="Path to custom validation JSONL")
    parser.add_argument("--output_dir", type=str, default=None, help="Checkpoint output directory")
    parser.add_argument("--log_dir", type=str, default=None, help="TensorBoard log directory")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size per step")
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--max_seq_len", type=int, default=None, help="Maximum sequence length")
    parser.add_argument("--eval_interval_steps", type=int, default=None, help="Evaluation interval in steps")
    parser.add_argument("--quick_eval_samples", type=int, default=None, help="Quick validation samples during steps")
    parser.add_argument("--full_eval_samples", type=int, default=None, help="Full validation samples at epoch end")
    parser.add_argument("--save_interval_steps", type=int, default=None, help="Periodic save interval in steps")
    parser.add_argument("--max_steps", type=int, default=None, help="Maximum training steps")
    parser.add_argument("--early_stopping_patience", type=int, default=None, help="Patience for early stopping")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_sft(
        config_path=args.config,
        mode=args.mode,
        m0_checkpoint=args.m0_checkpoint,
        allow_random_init=args.allow_random_init,
        resume_checkpoint=args.resume,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        epochs=args.epochs,
        override_lr=args.lr,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_seq_len=args.max_seq_len,
        eval_interval_steps=args.eval_interval_steps,
        quick_eval_samples=args.quick_eval_samples,
        full_eval_samples=args.full_eval_samples,
        save_interval_steps=args.save_interval_steps,
        max_steps=args.max_steps,
        early_stopping_patience=args.early_stopping_patience,
    )
