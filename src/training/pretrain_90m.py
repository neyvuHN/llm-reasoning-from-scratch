"""
90M Model Joint Pre-training Engine with Multi-GPU DDP & Kaggle Resilience.
Complies with PLAN_90M_SCALING_EXECUTION.md:
- 1 single unified pre-training phase (~210M tokens) with seamless Cosine Decay.
- PyTorch DistributedDataParallel (DDP) support for Kaggle Dual NVIDIA Tesla T4.
- Tier 1 local checkpoints every 200 steps to interim_checkpoint.pt.
- Tier 2 cloud sync every 1,000 steps or on Best Validation Loss to Kaggle Dataset (llm-reasoning-90m-checkpoints).
- Cross-Session Auto-Resume: Automatically finds and resumes training from previous session checkpoints.
- Graceful shutdown before Kaggle 12-hour session timeout.
"""

from __future__ import annotations

import argparse
import csv
import datetime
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
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..model.transformer import TransformerLM
from ..tokenizer.bpe import ByteLevelBPETokenizer
from ..data.dataset import BinaryPretrainDataset, PretrainDataset
from .checkpoint import CheckpointManager
from .kaggle_resilience import KaggleResilienceEngine
from .sft import parse_simple_yaml


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    if _HAS_YAML:
        return yaml.safe_load(content)
    return parse_simple_yaml(content)

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TENSORBOARD = True
except ImportError:
    _HAS_TENSORBOARD = False


def setup_distributed() -> Tuple[bool, int, int, int, torch.device]:
    """
    Initializes distributed training environment (DDP) if launched with torchrun,
    or falls back cleanly to single-GPU or CPU.
    Configures collective timeout (30 minutes) to prevent premature NCCL desync during I/O.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        timeout_delta = datetime.timedelta(minutes=30)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", timeout=timeout_delta)
            device = torch.device(f"cuda:{local_rank}")
        else:
            dist.init_process_group(backend="gloo", timeout=timeout_delta)
            device = torch.device("cpu")
        is_ddp = True
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        is_ddp = False
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    return is_ddp, rank, local_rank, world_size, device


def cleanup_distributed(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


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


def evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_fp16: bool = False,
    max_eval_batches: int = 50,
    is_ddp: bool = False,
) -> float:
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_valid_tokens = 0
    total_batches = 0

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

            total_loss_sum += loss.item() * valid_tokens
            total_valid_tokens += valid_tokens
            total_batches += 1
            if total_batches >= max_eval_batches:
                break

    # Synchronize and aggregate token-weighted loss across all DDP ranks
    if is_ddp and dist.is_initialized():
        stats = torch.tensor([total_loss_sum, float(total_valid_tokens)], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss_sum = stats[0].item()
        total_valid_tokens = int(stats[1].item())

    model.train(was_training)
    if total_valid_tokens == 0:
        return 0.0
    return total_loss_sum / total_valid_tokens


def train_90m_pretrain(
    config_path: str = "configs/model_90m.yaml",
    resume_checkpoint: Optional[str] = None,
    auto_resume: bool = True,
    data_bin: Optional[str] = None,
    val_bin: Optional[str] = None,
    max_steps: Optional[int] = None,
    override_lr: Optional[float] = None,
    session_max_hours: Optional[float] = 11.5,
):
    is_ddp, rank, local_rank, world_size, device = setup_distributed()
    is_main_process = (rank == 0)

    try:
        config = load_yaml_config(config_path)

        if is_main_process:
            print(f"=== Starting 90M Model Pre-training Engine ===")
            print(f"Distributed DDP: {is_ddp} (World size: {world_size}, Local rank: {local_rank})")
            print(f"Primary Device: {device} ({torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU'})")

        # 1. Directories & Logging (Rank 0 only)
        r_cfg = config.get("resilience", {})
        ckpt_dir = r_cfg.get("checkpoint_dir", "checkpoints/pretrain_90m")
        log_dir = config.get("logging", {}).get("log_dir", "logs/pretrain_90m")

        if is_main_process:
            os.makedirs(ckpt_dir, exist_ok=True)
            os.makedirs(log_dir, exist_ok=True)

        metrics_csv_path = os.path.join(log_dir, "metrics.csv")
        csv_file = None
        csv_writer = None
        if is_main_process:
            csv_exists = os.path.exists(metrics_csv_path)
            csv_file = open(metrics_csv_path, "a", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            if not csv_exists:
                csv_writer.writerow(["step", "epoch", "train_loss", "val_loss", "learning_rate", "tokens_processed", "tok_per_sec", "timestamp"])

        tb_writer = SummaryWriter(log_dir=log_dir) if (is_main_process and _HAS_TENSORBOARD) else None

        # 2. Kaggle Resilience Engine (Rank 0 only manages cloud sync)
        resilience = None
        if is_main_process:
            resilience = KaggleResilienceEngine(
                local_checkpoint_dir=ckpt_dir,
                dataset_slug=r_cfg.get("dataset_slug", "llm-reasoning-90m-checkpoints"),
                stage="pretrain",
                interim_save_steps=r_cfg.get("interim_save_steps", 200),
                cloud_sync_steps=r_cfg.get("cloud_sync_steps", 1000),
            )
            resilience.ensure_dataset_exists()

        # 3. Resolve Checkpoint for Auto-Resume
        checkpoint_to_load = resume_checkpoint
        if not checkpoint_to_load and auto_resume and is_main_process:
            checkpoint_to_load = resilience.find_auto_resume_checkpoint()

        # Broadcast checkpoint path to all DDP ranks
        if is_ddp:
            path_list = [checkpoint_to_load if is_main_process else None]
            dist.broadcast_object_list(path_list, src=0)
            checkpoint_to_load = path_list[0]

        # 4. Load Datasets
        t_cfg = config.get("training", {})
        seq_len = t_cfg.get("seq_len", 512)
        batch_size = t_cfg.get("batch_size", 16)
        grad_accum_steps = t_cfg.get("grad_accum_steps", 2)

        data_bin_path = data_bin or "artifacts/pretrain_cache/train_joint_90m.bin"
        val_bin_path = val_bin or "artifacts/pretrain_cache/val_joint_90m.bin"

        if not os.path.exists(data_bin_path):
            raise FileNotFoundError(
                f"Binary training dataset not found at {data_bin_path}. "
                "Please run `python -m scripts.prepare_90m_joint_pretrain` first."
            )

        if is_main_process:
            print(f"Loading memory-mapped binary dataset from: {data_bin_path}")
        train_dataset = BinaryPretrainDataset(data_bin_path, seq_len=seq_len)

        if not val_bin_path or not os.path.isfile(val_bin_path):
            raise FileNotFoundError(
                f"Missing independent validation dataset: {val_bin_path}. "
                "Evaluating on training data as fallback is strictly prohibited to guarantee independent validation."
            )
        val_dataset = BinaryPretrainDataset(val_bin_path, seq_len=seq_len)

        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
        )

        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            shuffle=False,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
        )

        effective_batch_tokens = batch_size * seq_len * grad_accum_steps * world_size
        target_tokens = t_cfg.get("total_target_tokens", 210000000)
        total_optimizer_steps = max_steps or math.ceil(target_tokens / effective_batch_tokens)
        warmup_steps = int(total_optimizer_steps * t_cfg.get("warmup_ratio", 0.05))

        if is_main_process:
            print(f"--- Training Horizon ---")
            print(f"Total Target Tokens:     {target_tokens:,} (~210M tokens)")
            print(f"Effective Batch Tokens:   {effective_batch_tokens:,} tokens/step (bs={batch_size}, gpus={world_size}, accum={grad_accum_steps})")
            print(f"Total Optimizer Steps:    {total_optimizer_steps:,} steps")
            print(f"Warmup Steps:             {warmup_steps:,} steps")

        # 5. Initialize Model
        m_cfg = config["model"]
        raw_model = TransformerLM(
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

        if is_main_process:
            p_info = raw_model.count_parameters()
            print(f"90M Model Parameters: {p_info['total_parameters']:,} (Trainable: {p_info['trainable_parameters']:,})")

        # 6. Optimizer & Scheduler
        lr = override_lr or float(t_cfg.get("learning_rate", 3e-4))
        min_lr_ratio = float(t_cfg.get("min_lr_ratio", 0.1))
        weight_decay = float(t_cfg.get("weight_decay", 0.1))

        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=lr,
            betas=(float(t_cfg.get("beta1", 0.9)), float(t_cfg.get("beta2", 0.95))),
            weight_decay=weight_decay,
        )

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_optimizer_steps,
            min_lr_ratio=min_lr_ratio,
        )

        use_fp16 = (t_cfg.get("precision", "fp16") == "fp16") and torch.cuda.is_available()
        scaler = get_grad_scaler("cuda" if torch.cuda.is_available() else "cpu", enabled=use_fp16)

        global_step = 0
        tokens_processed = 0
        best_val_loss = float("inf")
        start_epoch = 0
        resume_batch_idx = 0

        # 7. Restore Checkpoint if Available
        if checkpoint_to_load and os.path.exists(checkpoint_to_load):
            ckpt_mgr = CheckpointManager(ckpt_dir)
            ckpt_meta = ckpt_mgr.load_checkpoint(
                checkpoint_to_load,
                raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                restore_rng=True,
            )
            global_step = ckpt_meta.get("global_step", ckpt_meta.get("step", 0))
            tokens_processed = ckpt_meta.get("progress", {}).get(
                "tokens_processed", global_step * effective_batch_tokens
            )
            start_epoch = ckpt_meta.get("epoch", 0)
            resume_batch_idx = ckpt_meta.get("progress", {}).get("next_batch_idx", 0)
            best_val_loss = ckpt_meta.get("val_loss", float("inf"))
            if is_main_process:
                print(f"🔄 [Auto-Resume Success] Resumed training at Step {global_step}/{total_optimizer_steps} | Tokens: {tokens_processed / 1e6:.2f}M | Best Val Loss: {best_val_loss:.4f}")

        # Wrap with DDP
        if is_ddp:
            model = nn.parallel.DistributedDataParallel(raw_model, device_ids=[local_rank], output_device=local_rank)
        else:
            model = raw_model

        # Initial validation baseline
        if global_step == 0:
            if is_main_process:
                print("Computing initial validation baseline...")
            init_loss = evaluate_val_loss(raw_model, val_loader, device=device, use_fp16=use_fp16, is_ddp=is_ddp)
            if is_main_process:
                print(f"Initial Validation Loss: {init_loss:.4f} (PPL: {math.exp(min(100, init_loss)):.2f})")

        # 8. Training Loop
        model.train()
        grad_clip = float(t_cfg.get("grad_clip", 1.0))
        eval_steps = r_cfg.get("eval_steps", 500)
        interim_steps = r_cfg.get("interim_save_steps", 200)
        cloud_sync_steps = r_cfg.get("cloud_sync_steps", 1000)

        session_start_time = time.time()
        step_start_time = time.time()
        running_loss = 0.0
        running_micro_batches = 0
        last_train_loss = 0.0

        if is_main_process:
            print(f"\n🚀 Beginning Execution from Step {global_step} to {total_optimizer_steps}...")

        session_timeout_triggered = False
        last_completed_batch_idx = resume_batch_idx

        for epoch in range(start_epoch, 9999):
            if is_ddp and train_sampler is not None:
                train_sampler.set_epoch(epoch)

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
                running_micro_batches += 1

                should_update = (
                    (batch_idx + 1) % grad_accum_steps == 0
                    or (batch_idx + 1) == len(train_loader)
                )

                if should_update:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)

                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    new_scale = scaler.get_scale()

                    optimizer_updated = (new_scale >= old_scale)
                    if optimizer_updated:
                        scheduler.step()
                        global_step += 1
                        last_completed_batch_idx = batch_idx + 1

                    optimizer.zero_grad(set_to_none=True)
                    tokens_processed += batch_size * seq_len * group_size * world_size

                    # Periodic Logging (every 50 steps on Rank 0)
                    if is_main_process and global_step > 0 and global_step % 50 == 0 and optimizer_updated:
                        step_time = time.time() - step_start_time
                        last_train_loss = running_loss / max(1, running_micro_batches)
                        tok_per_sec = (running_micro_batches * batch_size * seq_len * world_size) / max(0.001, step_time)
                        current_lr = scheduler.get_last_lr()[0]

                        print(
                            f"Step {global_step:5d}/{total_optimizer_steps} | "
                            f"Loss: {last_train_loss:.4f} | "
                            f"LR: {current_lr:.2e} | "
                            f"Speed: {tok_per_sec:,.0f} tok/s | "
                            f"Tokens: {tokens_processed / 1e6:.2f}M / {target_tokens / 1e6:.1f}M"
                        )

                        if tb_writer:
                            tb_writer.add_scalar("Train/Loss", last_train_loss, global_step)
                            tb_writer.add_scalar("Train/LR", current_lr, global_step)
                            tb_writer.add_scalar("Train/TokPerSec", tok_per_sec, global_step)
                            tb_writer.flush()

                        running_loss = 0.0
                        running_micro_batches = 0
                        step_start_time = time.time()

                    # Tier 1: Local Interim Checkpoint (every interim_steps on Rank 0)
                    if global_step > 0 and global_step % interim_steps == 0 and optimizer_updated:
                        if is_main_process:
                            resilience.save_interim_checkpoint(
                                model=raw_model,
                                optimizer=optimizer,
                                scheduler=scheduler,
                                step=global_step,
                                epoch=epoch,
                                val_loss=best_val_loss,
                                config=config,
                                scaler=scaler,
                                tokens_processed=tokens_processed,
                                extra_meta={"next_batch_idx": last_completed_batch_idx},
                            )
                        if is_ddp:
                            dist.barrier()

                    # Evaluation & Cloud Sync (every 500 / 1000 steps)
                    should_eval = (global_step > 0 and global_step % eval_steps == 0 and optimizer_updated) or (global_step >= total_optimizer_steps)
                    if should_eval:
                        val_loss = evaluate_val_loss(raw_model, val_loader, device=device, use_fp16=use_fp16, is_ddp=is_ddp)
                        val_ppl = math.exp(min(100, val_loss))
                        is_best = val_loss < best_val_loss
                        if is_best:
                            best_val_loss = val_loss

                        if is_main_process:
                            print(f"\n📊 Evaluation at Step {global_step}: Train Loss = {last_train_loss:.4f} | Val Loss = {val_loss:.4f} | Val PPL = {val_ppl:.2f}")
                            if is_best:
                                print(f"⭐ New BEST 90M Model! (Val Loss: {best_val_loss:.4f})")

                            if tb_writer:
                                tb_writer.add_scalar("Val/Loss", val_loss, global_step)
                                tb_writer.add_scalar("Val/Perplexity", val_ppl, global_step)
                                tb_writer.flush()

                            if csv_writer:
                                csv_writer.writerow([
                                    global_step, epoch, f"{last_train_loss:.4f}", f"{val_loss:.4f}",
                                    f"{scheduler.get_last_lr()[0]:.2e}", tokens_processed, f"{tok_per_sec if 'tok_per_sec' in locals() else 0:.0f}",
                                    time.strftime("%Y-%m-%d %H:%M:%S")
                                ])
                                csv_file.flush()

                            # Tier 2: Cloud Sync to Kaggle Dataset (every cloud_sync_steps or Best Val Loss)
                            should_cloud_sync = (global_step % cloud_sync_steps == 0) or is_best or (global_step >= total_optimizer_steps)
                            if should_cloud_sync:
                                resilience.save_and_sync_checkpoint(
                                    model=raw_model,
                                    optimizer=optimizer,
                                    scheduler=scheduler,
                                    step=global_step,
                                    epoch=epoch,
                                    val_loss=val_loss,
                                    config=config,
                                    scaler=scaler,
                                    tokens_processed=tokens_processed,
                                    is_best=is_best,
                                    extra_meta={"next_batch_idx": last_completed_batch_idx},
                                )

                        # All ranks synchronize after evaluation & checkpoint writes
                        if is_ddp:
                            dist.barrier()

                    # Check Session Timeout & Horizon Stop Condition at Clean Optimizer Boundary
                    stop_signal = torch.tensor([0], dtype=torch.int32, device=device)
                    if is_main_process:
                        if session_max_hours is not None:
                            elapsed_hours = (time.time() - session_start_time) / 3600.0
                            if elapsed_hours >= session_max_hours:
                                print(f"\n⏰ [Session Limit] Reached {elapsed_hours:.2f} hours. Stopping at clean optimizer boundary (step {global_step}, next_batch {last_completed_batch_idx}).")
                                stop_signal[0] = 1
                        if global_step >= total_optimizer_steps and stop_signal[0] == 0:
                            stop_signal[0] = 2

                    if is_ddp:
                        dist.broadcast(stop_signal, src=0)

                    if stop_signal.item() == 1:
                        session_timeout_triggered = True
                        break
                    elif stop_signal.item() == 2:
                        break

            if session_timeout_triggered or global_step >= total_optimizer_steps:
                break

            # Natural epoch boundary: reset cursor for next epoch
            resume_batch_idx = 0
            last_completed_batch_idx = 0

        # Final Save (Rank 0 saves and syncs, all ranks wait at barrier before cleanup)
        if is_main_process:
            final_note = "Session 1 State-Gate Checkpoint" if session_timeout_triggered else "Pre-training 210M Tokens Complete"
            print(f"\n💾 Saving {final_note} at step {global_step} (Synchronous Cloud Sync)...")
            resilience.save_and_sync_checkpoint(
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=global_step,
                epoch=epoch,
                val_loss=best_val_loss,
                config=config,
                scaler=scaler,
                tokens_processed=tokens_processed,
                is_best=False,
                force_synchronous=True,  # Crucial: block until upload completes before process exit
                extra_meta={
                    "status": "session_completed" if session_timeout_triggered else "pretrain_completed",
                    "next_batch_idx": last_completed_batch_idx,
                },
            )
            resilience.wait_for_pending_sync(timeout=300)

            if csv_file:
                csv_file.close()
            if tb_writer:
                tb_writer.close()

            print(f"=== 90M Pre-training Execution Finished ===")
            print(f"Final Step: {global_step:,} | Total Tokens: {tokens_processed / 1e6:.2f}M | Best Val Loss: {best_val_loss:.4f}")

        if is_ddp:
            dist.barrier()

    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain 90M Model with DDP and Kaggle Resilience.")
    parser.add_argument("--config", type=str, default="configs/model_90m.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Explicit checkpoint file to resume")
    parser.add_argument("--auto_resume", action="store_true", default=True, help="Auto-search for latest checkpoint")
    parser.add_argument("--data_bin", type=str, default=None, help="Training binary dataset path")
    parser.add_argument("--val_bin", type=str, default=None, help="Validation binary dataset path")
    parser.add_argument("--max_steps", type=int, default=None, help="Override total optimizer steps")
    parser.add_argument("--override_lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--session_max_hours", type=float, default=11.5, help="Session timeout in hours (default: 11.5h)")
    args = parser.parse_args()

    train_90m_pretrain(
        config_path=args.config,
        resume_checkpoint=args.resume,
        auto_resume=args.auto_resume,
        data_bin=args.data_bin,
        val_bin=args.val_bin,
        max_steps=args.max_steps,
        override_lr=args.override_lr,
        session_max_hours=args.session_max_hours,
    )
