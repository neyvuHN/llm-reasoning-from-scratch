"""
Chain-of-Thought SFT Engine for 90M Model (Phase 5).
Complies with PLAN_90M_SCALING_EXECUTION.md and Senior Review Fixes:
- Uses 90M parameter architecture (d_model=768, 12 layers, 12 heads).
- Context window expanded to 1024 tokens (optimized for reasoning chains).
- SFTDataset API compatibility: loads JSONL samples properly into List[Dict[str, str]].
- Fail-Fast Base Checkpoint: raises FileNotFoundError if M0 base model is missing (never trains random weights).
- Complete Resumption: restores exact step, epoch, batch index, and early stopping state.
- Epoch-Boundary Early Stopping: patience tracked accurately per epoch.
- Dedicated SFT namespace: stage="sft_cot" prevents pretrain checkpoint collisions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
from ..evaluation.evaluator import GSM8KEvaluator
from ..inference.engine import InferenceEngine
from .checkpoint import CheckpointManager
from .kaggle_resilience import KaggleResilienceEngine
from .sft import parse_simple_yaml

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TENSORBOARD = True
except ImportError:
    _HAS_TENSORBOARD = False


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    if _HAS_YAML:
        return yaml.safe_load(content)
    return parse_simple_yaml(content)


def get_autocast(device_type: str, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def get_grad_scaler(device_type: str, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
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


def evaluate_sft_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_fp16: bool = False,
    max_batches: int = 50,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_valid_tokens = 0
    batches = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            valid_tokens = (labels[:, 1:] != -100).sum().item()
            if valid_tokens == 0:
                continue

            device_type = "cuda" if device.type == "cuda" else "cpu"
            with get_autocast(device_type, enabled=use_fp16):
                _, loss, _ = model(input_ids, labels=labels)

            total_loss += loss.item() * valid_tokens
            total_valid_tokens += valid_tokens
            batches += 1
            if batches >= max_batches:
                break

    model.train(was_training)
    if total_valid_tokens == 0:
        return 0.0
    return total_loss / total_valid_tokens


def train_90m_cot_sft(
    config_path: str = "configs/sft_90m.yaml",
    base_checkpoint: Optional[str] = None,
    resume_checkpoint: Optional[str] = None,
    auto_resume: bool = False,
    max_steps: Optional[int] = None,
):
    config = load_yaml_config(config_path)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting 90M Model Chain-of-Thought SFT Engine on {device} ===")

    s_cfg = config.get("sft", {})
    seq_len = s_cfg.get("seq_len", 1024)
    batch_size = s_cfg.get("batch_size", 4)
    grad_accum_steps = s_cfg.get("grad_accum_steps", 4)
    epochs = s_cfg.get("epochs", 10)
    epoch_patience = s_cfg.get("early_stopping_patience", 4)

    ckpt_dir = s_cfg.get("cot_checkpoint_dir", "checkpoints/sft_90m_cot")
    log_dir = s_cfg.get("cot_log_dir", "logs/sft_90m_cot")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 1. Load Tokenizer
    tok_path = config.get("tokenizer", {}).get("path", "artifacts/tokenizer")
    tokenizer = ByteLevelBPETokenizer.load(tok_path)
    print(f"Loaded Tokenizer from {tok_path} with vocab size: {len(tokenizer.vocab):,}")

    # 2. Load JSONL Samples and construct SFTDataset
    train_file = s_cfg.get("cot_train_file", "data/processed/cot_sft_train.jsonl")
    val_file = s_cfg.get("cot_val_file", "data/processed/cot_sft_val.jsonl")

    if not os.path.exists(train_file):
        raise FileNotFoundError(
            f"SFT training data not found at {train_file}. "
            "Please ensure data preparation has exported cot_sft_train.jsonl."
        )

    print(f"Reading JSONL dataset files for SFT (Context Window: {seq_len})...")
    train_samples: List[Dict[str, str]] = []
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                train_samples.append(json.loads(line.strip()))

    val_samples: List[Dict[str, str]] = []
    if not os.path.exists(val_file):
        raise FileNotFoundError(
            f"SFT validation data not found at {val_file}. "
            "Please ensure data preparation has exported cot_sft_val.jsonl."
        )
    with open(val_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                val_samples.append(json.loads(line.strip()))

    train_dataset = SFTDataset(samples=train_samples, tokenizer=tokenizer, max_seq_len=seq_len)
    val_dataset = SFTDataset(samples=val_samples, tokenizer=tokenizer, max_seq_len=seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    total_steps = max_steps or (math.ceil(len(train_loader) / grad_accum_steps) * epochs)
    warmup_steps = int(total_steps * s_cfg.get("warmup_ratio", 0.05))

    print(f"Training samples: {len(train_dataset):,} | Batches/epoch: {len(train_loader):,}")
    print(f"Total SFT steps:  {total_steps:,} (Epochs: {epochs}, Batch: {batch_size}, Accum: {grad_accum_steps})")

    # 3. Model Initialization
    m_cfg = config["model"]
    model = TransformerLM(
        vocab_size=m_cfg.get("vocab_size", 8192),
        d_model=m_cfg.get("d_model", 768),
        n_layers=m_cfg.get("n_layers", 12),
        n_heads=m_cfg.get("n_heads", 12),
        head_dim=m_cfg.get("head_dim", 64),
        intermediate_size=m_cfg.get("intermediate_size", 2048),
        max_seq_len=m_cfg.get("max_seq_len", 2304),
        norm_eps=float(m_cfg.get("norm_eps", 1e-6)),
        dropout=float(m_cfg.get("dropout", 0.0)),
        rope_base=float(m_cfg.get("rope", {}).get("base", 10000.0)),
        weight_tying=m_cfg.get("weight_tying", True),
    ).to(device)

    # 4. Optimizer & Scaler
    lr = float(s_cfg.get("learning_rate", 1.0e-4))
    min_lr_ratio = float(s_cfg.get("min_lr_ratio", 0.1))
    weight_decay = float(s_cfg.get("weight_decay", 0.05))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
    )

    use_fp16 = (s_cfg.get("precision", "fp16") == "fp16") and torch.cuda.is_available()
    scaler = get_grad_scaler("cuda" if torch.cuda.is_available() else "cpu", enabled=use_fp16)

    # 5. Checkpoint Manager & Kaggle Resilience (Namespace: stage="sft_cot")
    ckpt_mgr = CheckpointManager(ckpt_dir)
    r_cfg = config.get("resilience", {})
    resilience = KaggleResilienceEngine(
        local_checkpoint_dir=ckpt_dir,
        dataset_slug=r_cfg.get("dataset_slug", "llm-reasoning-90m-checkpoints"),
        stage="sft_cot",
        interim_save_steps=r_cfg.get("interim_save_steps", 100),
        cloud_sync_steps=r_cfg.get("cloud_sync_steps", 250),
    )

    # 6. Load Pre-trained Base Weights or Resume SFT Checkpoint with Strict Fail-Fast
    step = 0
    start_epoch = 0
    resume_batch_idx = 0
    best_val_loss = float("inf")
    patience_counter = 0

    base_checkpoint_loaded = False

    if auto_resume and not resume_checkpoint:
        # Check if an interrupted SFT checkpoint exists in local or input mounts
        sft_candidate = resilience.find_auto_resume_checkpoint(target_checkpoint="latest.pt")
        if not sft_candidate:
            sft_candidate = resilience.find_auto_resume_checkpoint(target_checkpoint="best_m2_90m.pt")
        if sft_candidate and os.path.exists(sft_candidate):
            try:
                peek = torch.load(sft_candidate, map_location="cpu", weights_only=False)
                stage = str(peek.get("extra_meta", {}).get("stage", "")).lower()
                mode = str(peek.get("extra_meta", {}).get("mode", "")).lower()
                step_val = peek.get("global_step", peek.get("step", 0))
                
                # Distinguish between Pre-train base model and SFT checkpoint
                is_pretrain = "pretrain" in stage or "pretrain" in sft_candidate.lower() or step_val >= total_steps
                
                if not is_pretrain:
                    resume_checkpoint = sft_candidate
                    print(f"🔄 Auto-discovered existing SFT checkpoint to resume: {resume_checkpoint} (Step {step_val})")
                else:
                    base_checkpoint = sft_candidate
                    print(f"ℹ️ Discovered Pre-trained Base checkpoint: {base_checkpoint}. Will train SFT from Step 0.")
            except Exception as e:
                print(f"[Notice] Candidate peek skipped ({e}), continuing base lookup.")

    if resume_checkpoint and os.path.exists(resume_checkpoint):
        ckpt_meta = ckpt_mgr.load_checkpoint(
            resume_checkpoint, model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, device=device
        )
        ckpt_stage = str(ckpt_meta.get("extra_meta", {}).get("stage", "")).lower()
        raw_step = ckpt_meta.get("global_step", ckpt_meta.get("step", 0))

        if "pretrain" in ckpt_stage or raw_step >= total_steps:
            print(f"ℹ️ Loaded checkpoint is from Pre-train stage (Step {raw_step}, Stage: '{ckpt_stage}'). Using as Base M0 Weights for SFT (Resetting step=0, epoch=0).")
            step = 0
            start_epoch = 0
            resume_batch_idx = 0
            best_val_loss = float("inf")
            patience_counter = 0
        else:
            step = raw_step
            start_epoch = ckpt_meta.get("epoch", 0)
            resume_batch_idx = ckpt_meta.get("progress", {}).get("next_batch_idx", 0)
            best_val_loss = ckpt_meta.get("val_loss", float("inf"))
            patience_counter = ckpt_meta.get("extra_meta", {}).get("patience_counter", 0)
            print(f"🔄 Resumed 90M CoT SFT from Step {step}, Epoch {start_epoch}, Batch {resume_batch_idx} (Val Loss: {best_val_loss:.4f})")

        base_checkpoint_loaded = True
    elif base_checkpoint and os.path.exists(base_checkpoint):
        ckpt_meta = ckpt_mgr.load_checkpoint(
            base_checkpoint, model, optimizer=None, scheduler=None, scaler=None, device=device
        )
        base_checkpoint_loaded = True
        print(f"✅ Successfully loaded 90M Pre-trained Base Weights from: {base_checkpoint}")
    else:
        # Search Kaggle Resilience Engine or /kaggle/input for pretrain checkpoint
        candidate = resilience.find_auto_resume_checkpoint(target_checkpoint="best_m0_90m_weights.pt")
        if not candidate:
            candidate = resilience.find_auto_resume_checkpoint(target_checkpoint="best_m0_90m.pt")
        if not candidate:
            for p in glob.glob("/kaggle/input/**/best_m0_90m*.pt", recursive=True) + glob.glob("/kaggle/input/**/latest.pt", recursive=True):
                if os.path.exists(p) and os.path.getsize(p) > 200 * 1024 * 1024:
                    candidate = p
                    break
        if candidate and os.path.exists(candidate):
            ckpt_mgr.load_checkpoint(candidate, model, optimizer=None, scheduler=None, scaler=None, device=device)
            base_checkpoint_loaded = True
            print(f"✅ Auto-discovered and loaded 90M Pre-trained Base Weights from: {candidate}")

    # FAIL-FAST: Never train random weights for CoT SFT
    if not base_checkpoint_loaded:
        raise FileNotFoundError(
            "CRITICAL: Cannot start CoT SFT: Pre-trained M0-90M base checkpoint is missing. "
            f"Explicit path checked: {base_checkpoint}. "
            "CoT fine-tuning requires a valid pretrained base model; random weight initialization is strictly forbidden."
        )

    # 7. Training Loop
    model.train()
    grad_clip = float(s_cfg.get("grad_clip", 1.0))
    eval_steps = s_cfg.get("eval_steps", 100)
    save_steps = s_cfg.get("save_steps", 250)

    running_loss = 0.0
    running_micros = 0
    tb_writer = SummaryWriter(log_dir=log_dir) if _HAS_TENSORBOARD else None

    print(f"\n🚀 Beginning 90M CoT Fine-Tuning from Epoch {start_epoch + 1}/{epochs} (Step {step}/{total_steps})...")

    for epoch in range(start_epoch, epochs):
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < resume_batch_idx:
                continue

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            group_start = (batch_idx // grad_accum_steps) * grad_accum_steps
            group_size = min(grad_accum_steps, len(train_loader) - group_start)

            with get_autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=use_fp16):
                _, raw_loss, _ = model(input_ids, labels=labels)
                loss = raw_loss / group_size

            scaler.scale(loss).backward()
            running_loss += raw_loss.detach().item()
            running_micros += 1

            should_update = (
                (batch_idx + 1) % grad_accum_steps == 0
                or (batch_idx + 1) == len(train_loader)
            )

            if should_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                new_scale = scaler.get_scale()

                if new_scale >= old_scale:
                    scheduler.step()
                    step += 1

                optimizer.zero_grad(set_to_none=True)

                if step > 0 and step % s_cfg.get("log_steps", 20) == 0:
                    avg_train_loss = running_loss / max(1, running_micros)
                    current_lr = scheduler.get_last_lr()[0]
                    print(f"Epoch {epoch + 1}/{epochs} | Step {step:4d}/{total_steps} | SFT Loss: {avg_train_loss:.4f} | LR: {current_lr:.2e}")
                    if tb_writer:
                        tb_writer.add_scalar("SFT/TrainLoss", avg_train_loss, step)
                        tb_writer.add_scalar("SFT/LR", current_lr, step)
                        tb_writer.flush()
                    running_loss = 0.0
                    running_micros = 0

                # Periodic Evaluation inside epoch (for tracking and logging)
                if step > 0 and (step % eval_steps == 0 or step >= total_steps):
                    step_val_loss = evaluate_sft_loss(model, val_loader, device=device, use_fp16=use_fp16)
                    val_ppl = math.exp(min(100, step_val_loss))
                    print(f"---> [Step {step}] Val Loss: {step_val_loss:.4f} (PPL: {val_ppl:.2f})")
                    if tb_writer:
                        tb_writer.add_scalar("SFT/ValLoss", step_val_loss, step)
                        tb_writer.flush()

                # Periodic Cloud Sync (every save_steps)
                if step > 0 and step % save_steps == 0:
                    resilience.save_and_sync_checkpoint(
                        model, optimizer, scheduler, step, epoch, best_val_loss, config, scaler,
                        is_best=False, extra_meta={"next_batch_idx": batch_idx + 1, "patience_counter": patience_counter}
                    )

                if step >= total_steps:
                    break

        # EPOCH BOUNDARY EVALUATION: Early stopping and best model selection occur at epoch end
        print(f"\n📊 === Epoch {epoch + 1}/{epochs} Evaluation ===")
        epoch_val_loss = evaluate_sft_loss(model, val_loader, device=device, use_fp16=use_fp16, max_batches=200)
        epoch_ppl = math.exp(min(100, epoch_val_loss))
        is_best_epoch = epoch_val_loss < best_val_loss
        print(f"Epoch {epoch + 1} Val Loss: {epoch_val_loss:.4f} (PPL: {epoch_ppl:.2f}) | Previous Best: {best_val_loss:.4f}")

        if is_best_epoch:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            best_full_path = os.path.join(ckpt_dir, "best_m2_90m.pt")
            best_weights_path = os.path.join(ckpt_dir, "best_m2_90m_weights.pt")
            ckpt_mgr.save_checkpoint("best_m2_90m.pt", model, optimizer, scheduler, step, epoch, epoch_val_loss, config, scaler, next_batch_idx=len(train_loader))
            ckpt_mgr.save_weights_only("best_m2_90m_weights.pt", model, config, {"step": step, "epoch": epoch + 1, "val_loss": epoch_val_loss})
            print(f"⭐ New BEST 90M M2 Checkpoint: {best_full_path} & {best_weights_path}")
            resilience.save_and_sync_checkpoint(
                model, optimizer, scheduler, step, epoch + 1, epoch_val_loss, config, scaler,
                is_best=True, extra_meta={"next_batch_idx": len(train_loader), "patience_counter": patience_counter}
            )
        else:
            patience_counter += 1
            print(f"⚠️ Epoch validation loss did not improve. Patience: {patience_counter}/{epoch_patience}")
            if patience_counter >= epoch_patience:
                print(f"🛑 Early stopping triggered at end of Epoch {epoch + 1} (Patience: {epoch_patience} epochs).")
                break

        if step >= total_steps:
            break

        # Natural epoch boundary: reset cursor for next epoch
        resume_batch_idx = 0

    # Final Save with Synchronous Cloud Upload
    final_m2_path = os.path.join(ckpt_dir, "final_m2_90m_weights.pt")
    ckpt_mgr.save_weights_only("final_m2_90m_weights.pt", model, config, {"step": step, "val_loss": best_val_loss, "status": "completed"})
    resilience.save_and_sync_checkpoint(
        model, optimizer, scheduler, step, epochs, best_val_loss, config, scaler,
        is_best=False, force_synchronous=True, extra_meta={"status": "sft_completed", "next_batch_idx": len(train_loader)}
    )
    resilience.wait_for_pending_sync(timeout=300)

    print(f"\n✅ 90M CoT SFT Completed! Best Validation Loss: {best_val_loss:.4f}")
    print(f"Final Weights: {final_m2_path}")

    if tb_writer:
        tb_writer.close()
    return best_val_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 90M Chain-of-Thought SFT.")
    parser.add_argument("--config", type=str, default="configs/sft_90m.yaml")
    parser.add_argument("--base_checkpoint", type=str, default=None, help="Base pre-trained 90M checkpoint")
    parser.add_argument("--resume", type=str, default=None, help="Resume interrupted SFT run")
    parser.add_argument("--auto_resume", action="store_true", default=False, help="Auto-resume interrupted SFT run")
    parser.add_argument("--max_steps", type=int, default=None, help="Override SFT steps")
    args = parser.parse_args()

    train_90m_cot_sft(
        config_path=args.config,
        base_checkpoint=args.base_checkpoint,
        resume_checkpoint=args.resume,
        auto_resume=args.auto_resume,
        max_steps=args.max_steps,
    )
