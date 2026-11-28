"""
Pre-training Engine with Curriculum / Data Slice Chaining (200k -> 500k -> 1M stories).

Key Upgrades & Mathematical Fixes:
- Strict stage step vs global step tracking (fixes premature stopping on resume).
- Decoupled stage-wise cosine scheduler (with clamping [0.0, 1.0] and smooth decay).
- Dual resumption modes:
  * `--resume`: Restores exact optimizer, scheduler, scaler and step to resume an interrupted run.
  * `--from_stage_checkpoint`: Chains a new slice starting from final checkpoint of the previous stage with fresh scheduler.
- Checkpoint management:
  * `latest.pt`: crash recovery
  * `best_m0_{stage}k.pt`: best validation loss model for benchmarking
  * `final_m0_{stage}k.pt`: exact end-of-stage weights used to chain subsequent slices.
- Gradient accumulation: handles remainder micro-batch with exact dynamic group scaling.
- Mixed precision: skips step and scheduler advancement when GradScaler detects inf/nan.
- FP16 & token-weighted evaluation: faster validation matching training precision.
- Real-time logging:
  * TensorBoard logs train loss, LR, and tok/s accurately every 50 steps.
  * CSV logs valid running train loss instead of 0.0000.
- Dual-mode data loading: supports instant memory-mapped uint16 `.bin` datasets or streaming text.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional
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
from ..data.dataset import PretrainDataset, BinaryPretrainDataset, pack_text_stream_with_eos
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


def evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_fp16: bool = False,
    max_eval_batches: int = 50,
) -> float:
    """
    Evaluates token-weighted cross-entropy validation loss on TinyStories validation split.
    Uses FP16 autocast matching training precision for speed and memory efficiency.
    """
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_valid_tokens = 0
    total_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            # Count valid target tokens under Contract A
            valid_tokens = (labels[:, 1:] != -100).sum().item()
            if valid_tokens == 0:
                continue

            device_type = "cuda" if device.type == "cuda" else "cpu"
            with get_autocast(device_type, enabled=use_fp16):
                _, loss, _ = model(input_ids, labels=labels)

            total_loss_sum += loss.item() * valid_tokens
            total_valid_tokens += valid_tokens
            total_batches += 1
            if total_batches >= max_eval_batches:
                break

    model.train(was_training)
    if total_valid_tokens == 0:
        return 0.0
    return total_loss_sum / total_valid_tokens


def train_pretrain(
    config_path: str,
    resume_checkpoint: Optional[str] = None,
    from_stage_checkpoint: Optional[str] = None,
    stage_name: Optional[str] = None,
    data_bin: Optional[str] = None,
    val_bin: Optional[str] = None,
    data_start_idx: int = 0,
    data_end_idx: int = 200000,
    max_steps: Optional[int] = None,
    override_lr: Optional[float] = None,
):
    if not _HAS_YAML:
        raise ImportError("PyYAML is required to parse YAML config files. Install via `pip install pyyaml`.")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Pre-training Engine on {device} ===")
    stage_label = stage_name if stage_name else f"{data_start_idx // 1000}k->{data_end_idx // 1000}k"
    print(f"Stage: {stage_label} | Data Slice [{data_start_idx:,} -> {data_end_idx:,}]")

    # 1. Output directories
    ckpt_dir = config["checkpointing"].get("checkpoint_dir", "checkpoints/pretrain")
    log_dir = f"logs/pretrain_{stage_name}" if stage_name else "logs/pretrain"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    metrics_csv_path = os.path.join(log_dir, "metrics.csv")
    csv_exists = os.path.exists(metrics_csv_path)
    csv_file = open(metrics_csv_path, "a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(["step", "epoch", "train_loss", "val_loss", "learning_rate", "tokens_processed", "timestamp"])

    tb_writer = SummaryWriter(log_dir=log_dir) if _HAS_TENSORBOARD else None

    # 2. Load Tokenizer
    tok_dir = "artifacts/tokenizer"
    tokenizer = ByteLevelBPETokenizer.load(tok_dir)
    print(f"Loaded Tokenizer with vocab size: {len(tokenizer.vocab)}")

    seq_len = config["training"].get("seq_len", 512)
    batch_size = config["training"].get("batch_size", 16)
    num_stories = max(0, data_end_idx - data_start_idx)
    slice_end = data_end_idx

    # 3. Load Dataset (Dual Mode: Memory-Mapped uint16 .bin vs Streaming Text)
    if data_bin and os.path.exists(data_bin):
        print(f"Loading pre-tokenized training data via uint16 memory mapping from: {data_bin}")
        train_dataset = BinaryPretrainDataset(data_bin, seq_len=seq_len)
        if val_bin and os.path.exists(val_bin):
            print(f"Loading pre-tokenized validation data from: {val_bin}")
            val_dataset = BinaryPretrainDataset(val_bin, seq_len=seq_len)
        else:
            val_dataset = train_dataset
    else:
        # Check automatic cache directory
        cache_dir = "artifacts/pretrain_cache"
        os.makedirs(cache_dir, exist_ok=True)
        train_cache_bin = os.path.join(cache_dir, f"train_{data_start_idx}_{data_end_idx}.bin")
        val_cache_bin = os.path.join(cache_dir, "val.bin")

        if os.path.exists(train_cache_bin) and os.path.exists(val_cache_bin):
            print(f"Discovered cached pre-tokenized uint16 datasets in {cache_dir}. Loading via memmap...")
            train_dataset = BinaryPretrainDataset(train_cache_bin, seq_len=seq_len)
            val_dataset = BinaryPretrainDataset(val_cache_bin, seq_len=seq_len)
        else:
            from datasets import load_dataset
            print(f"Loading TinyStories train & validation splits...")
            ts_train = load_dataset("roneneldan/TinyStories", split="train")
            ts_val = load_dataset("roneneldan/TinyStories", split="validation")

            total_avail = len(ts_train)
            slice_end = min(data_end_idx, total_avail)
            num_stories = slice_end - data_start_idx
            print(f"Extracting slice [{data_start_idx:,} : {slice_end:,}] ({num_stories:,} stories)...")

            train_texts = [ts_train[i]["text"] for i in range(data_start_idx, slice_end)]
            val_texts = [ts_val[i]["text"] for i in range(min(5000, len(ts_val)))]

            # Pack into token streams with explicit <eos> boundary
            print("Packing training stream with <eos> delimiters...")
            train_stream = pack_text_stream_with_eos(train_texts, tokenizer, add_eos=True)
            print(f"Total training tokens in slice: {len(train_stream):,}")

            val_stream = pack_text_stream_with_eos(val_texts, tokenizer, add_eos=True)

            # Save to uint16 cache for instant subsequent loading
            try:
                import numpy as np
                print(f"Caching token streams to uint16 binary files in {cache_dir}...")
                train_arr = np.array(train_stream, dtype=np.uint16)
                train_arr.tofile(train_cache_bin)
                val_arr = np.array(val_stream, dtype=np.uint16)
                val_arr.tofile(val_cache_bin)
                print(f"Cached {len(train_stream):,} tokens into {train_cache_bin} ({train_arr.nbytes / 1e6:.2f} MB)")
            except Exception as e:
                print(f"[Notice] Could not write binary cache: {e}. Falling back to in-memory dataset.")

            train_dataset = PretrainDataset(train_stream, seq_len=seq_len)
            val_dataset = PretrainDataset(val_stream, seq_len=seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Train batches per epoch: {len(train_loader)} (effective tokens/batch = {batch_size * seq_len:,})")

    # 4. Initialize Model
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

    param_info = model.count_parameters()
    print(f"Model parameters: {param_info['total_parameters']:,} (Trainable: {param_info['trainable_parameters']:,})")

    # 5. Optimizer & Scheduling Setup
    grad_accum_steps = config["training"].get("grad_accum_steps", 2)
    epochs = config["training"].get("epochs", 1)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    stage_total_steps = max_steps or (steps_per_epoch * epochs)
    warmup_steps = int(stage_total_steps * 0.05)

    lr = override_lr or float(config["training"].get("learning_rate", 3e-4))
    weight_decay = float(config["training"].get("weight_decay", 0.1))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(config["training"].get("beta1", 0.9), config["training"].get("beta2", 0.95)),
        weight_decay=weight_decay,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=stage_total_steps
    )

    use_fp16 = (config["training"].get("precision", "fp16") == "fp16") and torch.cuda.is_available()
    scaler = get_grad_scaler("cuda" if torch.cuda.is_available() else "cpu", enabled=use_fp16)

    ckpt_mgr = CheckpointManager(ckpt_dir)
    global_step = 0
    stage_step = 0
    best_val_loss = float("inf")
    start_epoch = 0
    resume_batch_idx = 0

    # 6. Checkpoint Resumption Handling
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        # Case A: Resuming an interrupted training run mid-stage
        ckpt_meta = ckpt_mgr.load_checkpoint(
            resume_checkpoint, model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, device=device, restore_rng=True
        )
        global_step = ckpt_meta.get("global_step", ckpt_meta.get("step", 0))
        stage_step = ckpt_meta.get("stage_step", 0)
        start_epoch = ckpt_meta.get("epoch", 0)
        resume_batch_idx = ckpt_meta.get("progress", {}).get("next_batch_idx", stage_step * grad_accum_steps)
        best_val_loss = ckpt_meta.get("val_loss", float("inf"))
        print(f"Resumed interrupted run: global_step={global_step}, stage_step={stage_step}/{stage_total_steps}, epoch={start_epoch}, resuming at batch_idx={resume_batch_idx}, best_val_loss={best_val_loss:.4f}")

    elif from_stage_checkpoint and os.path.exists(from_stage_checkpoint):
        # Case B: Chaining a new stage from completed previous stage checkpoint (do not restore previous RNG)
        ckpt_meta = ckpt_mgr.load_checkpoint(
            from_stage_checkpoint, model, optimizer=optimizer, scaler=scaler, device=device, restore_rng=False
        )
        global_step = ckpt_meta.get("global_step", ckpt_meta.get("step", 0))
        stage_step = 0
        best_val_loss = float("inf")
        print(f"Chained from stage checkpoint {from_stage_checkpoint}: global_step={global_step}, fresh stage_step=0/{stage_total_steps}")
        if override_lr:
            print(f"Applied stage learning rate override: {override_lr:.2e}")

    # Initial Validation baseline
    print("Running initial validation check...")
    init_val_loss = evaluate_val_loss(model, val_loader, device=device, use_fp16=use_fp16)
    print(f"Initial Validation Loss: {init_val_loss:.4f} (Perplexity: {math.exp(min(100, init_val_loss)):.2f})")

    # 7. Main Training Loop
    model.train()
    grad_clip = float(config["training"].get("grad_clip", 1.0))
    eval_every = config["checkpointing"].get("periodic_steps", 500)
    tokens_processed = global_step * batch_size * seq_len * grad_accum_steps

    step_start_time = time.time()
    running_loss = 0.0
    running_micro_batches = 0
    last_logged_train_loss: Optional[float] = None

    print(f"Training for {stage_total_steps:,} stage optimizer steps (Global step: {global_step} -> {global_step + stage_total_steps})...")

    for epoch in range(start_epoch, epochs):
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            # Fast-forward batches if resuming mid-epoch
            if epoch == start_epoch and batch_idx < resume_batch_idx:
                continue

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            # Calculate dynamic accumulation group size (handles remainder micro-batches)
            group_start = (batch_idx // grad_accum_steps) * grad_accum_steps
            group_size = min(grad_accum_steps, len(train_loader) - group_start)

            with get_autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=use_fp16):
                _, raw_loss, _ = model(input_ids, labels=labels)
                loss = raw_loss / group_size

            scaler.scale(loss).backward()
            running_loss += raw_loss.detach().item()
            running_micro_batches += 1

            should_update = (
                (batch_idx + 1) % grad_accum_steps == 0
                or (batch_idx + 1) == len(train_loader)
            )

            if should_update:
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                new_scale = scaler.get_scale()

                # Robust Mixed Precision: only advance step & scheduler if optimizer actually updated
                optimizer_updated = (new_scale >= old_scale)
                if optimizer_updated:
                    scheduler.step()
                    global_step += 1
                    stage_step += 1

                optimizer.zero_grad(set_to_none=True)
                tokens_processed += batch_size * seq_len * group_size

                # Periodic Logging (every 50 steps)
                if stage_step > 0 and stage_step % 50 == 0 and optimizer_updated:
                    current_lr = scheduler.get_last_lr()[0]
                    step_time = time.time() - step_start_time
                    last_logged_train_loss = running_loss / max(1, running_micro_batches)
                    tok_per_sec = (running_micro_batches * batch_size * seq_len) / max(0.001, step_time)
                    print(
                        f"Step {stage_step:5d}/{stage_total_steps} (Global: {global_step}) | "
                        f"Train Loss: {last_logged_train_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Speed: {tok_per_sec:,.0f} tok/s | "
                        f"Tokens: {tokens_processed / 1e6:.2f}M"
                    )

                    if tb_writer:
                        tb_writer.add_scalar("Train/Loss", last_logged_train_loss, global_step)
                        tb_writer.add_scalar("Train/LearningRate", current_lr, global_step)
                        tb_writer.add_scalar("Train/TokensPerSecond", tok_per_sec, global_step)
                        tb_writer.flush()

                    running_loss = 0.0
                    running_micro_batches = 0
                    step_start_time = time.time()

                # Periodic Evaluation & Checkpointing (every 500 steps or end of stage)
                if (stage_step > 0 and stage_step % eval_every == 0) or stage_step >= stage_total_steps:
                    val_loss = evaluate_val_loss(model, val_loader, device=device, use_fp16=use_fp16)
                    val_ppl = math.exp(min(100, val_loss))
                    train_loss_val = last_logged_train_loss if last_logged_train_loss is not None else (running_loss / max(1, running_micro_batches))
                    print(f"\n---> Evaluation at Stage Step {stage_step} (Global {global_step}): Train Loss = {train_loss_val:.4f} | Val Loss = {val_loss:.4f} | Val PPL = {val_ppl:.2f}")

                    if tb_writer:
                        tb_writer.add_scalar("Val/Loss", val_loss, global_step)
                        tb_writer.add_scalar("Val/Perplexity", val_ppl, global_step)
                        tb_writer.flush()

                    # Write accurate metrics to CSV
                    csv_writer.writerow([
                        global_step, epoch, f"{train_loss_val:.4f}", f"{val_loss:.4f}",
                        f"{scheduler.get_last_lr()[0]:.2e}", tokens_processed, time.strftime("%Y-%m-%d %H:%M:%S")
                    ])
                    csv_file.flush()

                    current_data_cursor = data_start_idx + int((batch_idx + 1) / len(train_loader) * num_stories)

                    # Save latest checkpoint (for crash recovery)
                    ckpt_mgr.save_checkpoint(
                        filename="latest.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=global_step,
                        epoch=epoch,
                        val_loss=val_loss,
                        config=config,
                        scaler=scaler,
                        data_cursor=current_data_cursor,
                        stage_step=stage_step,
                        tokens_processed=tokens_processed,
                        stage_completed=False,
                        stage_start_idx=data_start_idx,
                        stage_end_idx=slice_end,
                        next_batch_idx=batch_idx + 1,
                    )

                    # Save best checkpoint (evaluated by validation loss)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        stage_tag = stage_name if stage_name else f"{slice_end//1000}k"
                        best_filename = f"best_m0_{stage_tag}.pt"
                        ckpt_mgr.save_checkpoint(
                            filename=best_filename,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=global_step,
                            epoch=epoch,
                            val_loss=val_loss,
                            config=config,
                            scaler=scaler,
                            data_cursor=current_data_cursor,
                            stage_step=stage_step,
                            tokens_processed=tokens_processed,
                            stage_completed=False,
                            stage_start_idx=data_start_idx,
                            stage_end_idx=slice_end,
                            next_batch_idx=batch_idx + 1,
                            extra_meta={"slice": f"{data_start_idx}-{slice_end}", "stage": stage_tag},
                        )
                        # Also save lightweight weights-only checkpoint for inference & downstream SFT
                        best_weights_filename = f"best_m0_{stage_tag}_weights.pt"
                        ckpt_mgr.save_weights_only(
                            filename=best_weights_filename,
                            model=model,
                            config=config,
                            extra_meta={"step": global_step, "val_loss": val_loss, "slice": f"{data_start_idx}-{slice_end}", "stage": stage_tag},
                        )
                        print(f"⭐ New BEST checkpoint saved: {best_filename} & {best_weights_filename} (val_loss: {val_loss:.4f})")

                if stage_step >= stage_total_steps:
                    break

        if stage_step >= stage_total_steps:
            break

    # If no periodic evaluation was triggered during a short run, evaluate now
    if best_val_loss == float("inf"):
        val_loss = evaluate_val_loss(model, val_loader, device=device, use_fp16=use_fp16)
        best_val_loss = val_loss

    # Save final stage checkpoint (to chain into subsequent slice)
    stage_tag = stage_name if stage_name else f"{slice_end//1000}k"
    final_filename = f"final_m0_{stage_tag}.pt"
    ckpt_mgr.save_checkpoint(
        filename=final_filename,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=global_step,
        epoch=epoch,
        val_loss=best_val_loss,
        config=config,
        scaler=scaler,
        data_cursor=slice_end,
        stage_step=stage_step,
        tokens_processed=tokens_processed,
        stage_completed=True,
        stage_start_idx=data_start_idx,
        stage_end_idx=slice_end,
        next_batch_idx=len(train_loader),
        extra_meta={"slice": f"{data_start_idx}-{slice_end}", "status": "completed", "stage": stage_tag},
    )
    # Also save lightweight weights-only checkpoint
    final_weights_filename = f"final_m0_{stage_tag}_weights.pt"
    ckpt_mgr.save_weights_only(
        filename=final_weights_filename,
        model=model,
        config=config,
        extra_meta={"step": global_step, "val_loss": best_val_loss, "status": "completed", "stage": stage_tag},
    )
    print(f"💾 Saved FINAL stage checkpoint: {final_filename} & weights-only: {final_weights_filename}")

    csv_file.close()
    if tb_writer:
        tb_writer.close()

    print(f"\n=== Pre-training Stage [{stage_label}] Completed Successfully! ===")
    print(f"Best Validation Loss: {best_val_loss:.4f} | Total Steps: {stage_step} (Global: {global_step})")
    return best_val_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain M0 with Data Slice Curriculum.")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--stage_name", type=str, default=None, help="Stage tag name (e.g. 'math', '500k')")
    parser.add_argument("--resume", type=str, default=None, help="Resume an interrupted run mid-stage")
    parser.add_argument(
        "--from_stage_checkpoint",
        type=str,
        default=None,
        help="Chain from a completed stage checkpoint (e.g. final_m0_200k.pt) with fresh stage scheduler",
    )
    parser.add_argument("--data_bin", type=str, default=None, help="Optional pre-tokenized uint16 train bin file")
    parser.add_argument("--val_bin", type=str, default=None, help="Optional pre-tokenized uint16 val bin file")
    parser.add_argument("--data_start_idx", type=int, default=0, help="Starting index of TinyStories slice")
    parser.add_argument("--data_end_idx", type=int, default=200000, help="Ending index of TinyStories slice")
    parser.add_argument("--max_steps", type=int, default=None, help="Max optimizer steps override for this stage")
    parser.add_argument("--override_lr", type=float, default=None, help="Override learning rate")
    args = parser.parse_args()

    train_pretrain(
        config_path=args.config,
        stage_name=args.stage_name,
        resume_checkpoint=args.resume,
        from_stage_checkpoint=args.from_stage_checkpoint,
        data_bin=args.data_bin,
        val_bin=args.val_bin,
        data_start_idx=args.data_start_idx,
        data_end_idx=args.data_end_idx,
        max_steps=args.max_steps,
        override_lr=args.override_lr,
    )
