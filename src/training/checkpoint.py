"""
Robust Checkpoint Manager for Model, Optimizer, Scheduler, RNG, and Training Progression.
Supports atomic writing (saving to temporary file first before moving) to prevent corrupt files.
"""

import os
import shutil
import tempfile
from typing import Any, Dict, Optional
import torch


class CheckpointManager:
    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_checkpoint(
        self,
        filename: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        step: int,
        epoch: int,
        val_loss: float,
        config: Dict[str, Any],
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
        data_cursor: int = 0,
        stage_step: int = 0,
        tokens_processed: int = 0,
        stage_completed: bool = False,
        stage_start_idx: int = 0,
        stage_end_idx: int = 0,
        next_batch_idx: int = 0,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Saves full checkpoint state atomically with structured progress tracking.
        """
        progress = {
            "stage_start_idx": stage_start_idx,
            "stage_end_idx": stage_end_idx,
            "stage_step": stage_step,
            "global_step": step,
            "epoch": epoch,
            "next_batch_idx": next_batch_idx,
            "tokens_processed": tokens_processed,
            "stage_completed": stage_completed,
        }

        state = {
            "step": step,
            "global_step": step,
            "stage_step": stage_step,
            "epoch": epoch,
            "val_loss": val_loss,
            "data_cursor": data_cursor,
            "progress": progress,
            "config": config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            },
            "extra_meta": extra_meta or {},
        }

        target_path = os.path.join(self.checkpoint_dir, filename)

        # Atomic save: write to temp file then rename
        tmp_fd, tmp_path = tempfile.mkstemp(dir=self.checkpoint_dir, prefix="tmp_ckpt_")
        os.close(tmp_fd)
        try:
            torch.save(state, tmp_path)
            shutil.move(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return target_path

    def save_weights_only(
        self,
        filename: str,
        model: torch.nn.Module,
        config: Optional[Dict[str, Any]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Saves a lightweight weights-only checkpoint for inference, evaluation, and downstream tasks.
        Excludes optimizer moments and training scheduler states (~75% smaller file size).
        """
        state = {
            "model_state_dict": model.state_dict(),
            "config": config or {},
            "extra_meta": extra_meta or {},
        }

        target_path = os.path.join(self.checkpoint_dir, filename)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=self.checkpoint_dir, prefix="tmp_weights_")
        os.close(tmp_fd)
        try:
            torch.save(state, tmp_path)
            shutil.move(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return target_path

    @staticmethod
    def load_checkpoint(
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        device: torch.device = torch.device("cpu"),
        restore_rng: bool = True,
    ) -> Dict[str, Any]:
        """
        Loads full checkpoint state and restores model/optimizer/scheduler/RNG.
        Safely loads to CPU first, preventing CUDA RNG crash and GPU memory spikes.
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

        print(f"Loading checkpoint from: {checkpoint_path}")
        # Always map to CPU first to prevent CUDA tensor type error in torch.set_rng_state()
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # 1. Restore model
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        # 2. Restore optimizer if provided
        if optimizer is not None and "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # 3. Restore scheduler if provided
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # 4. Restore GradScaler if provided
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        # 5. Restore RNG states (strictly on CPU ByteTensor)
        if restore_rng and "rng_state" in checkpoint:
            rng = checkpoint["rng_state"]
            if rng.get("torch") is not None:
                torch.set_rng_state(rng["torch"].cpu())
            if rng.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng["cuda"].cpu())

        step_val = checkpoint.get("global_step", checkpoint.get("step", 0))
        stage_step_val = checkpoint.get("stage_step", 0)
        print(f"Successfully restored checkpoint from step {step_val} (stage_step: {stage_step_val}, val_loss: {checkpoint.get('val_loss', 'N/A')})")
        return checkpoint
