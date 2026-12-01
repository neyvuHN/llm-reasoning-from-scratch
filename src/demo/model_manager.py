"""Lazy-loading model lifecycle manager keeping VRAM under 1.0 GB."""

import gc
from pathlib import Path
import time
from typing import Optional, Tuple, Union
import torch
import yaml

from src.inference.engine import InferenceEngine
from src.model.transformer import TransformerLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.training.checkpoint import CheckpointManager

from .registry import CheckpointEntry, get_checkpoint


class LazyModelManager:
    """
    Keeps only the ByteLevelBPETokenizer resident in memory and lazy-loads
    one TransformerLM checkpoint at a time with explicit VRAM cleanup.
    """

    def __init__(
        self,
        base_dir: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        tokenizer_subdir: str = "artifacts/tokenizer",
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        tokenizer_path = self.base_dir / tokenizer_subdir
        self.tokenizer = ByteLevelBPETokenizer.load(str(tokenizer_path))

        self.active_checkpoint_id: Optional[str] = None
        self.active_entry: Optional[CheckpointEntry] = None
        self.active_model: Optional[TransformerLM] = None
        self.active_engine: Optional[InferenceEngine] = None
        self.last_load_time_s: float = 0.0

    def unload(self) -> None:
        """Explicitly release active model weights and reclaim CPU/GPU memory."""
        if self.active_engine is not None:
            del self.active_engine
            self.active_engine = None
        if self.active_model is not None:
            del self.active_model
            self.active_model = None
        self.active_checkpoint_id = None
        self.active_entry = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def load(self, checkpoint_identifier: str) -> Tuple[InferenceEngine, CheckpointEntry]:
        """
        Return the InferenceEngine for the requested checkpoint.
        Unloads any previously active model before loading a different checkpoint.
        """
        entry = get_checkpoint(checkpoint_identifier)
        if (
            self.active_checkpoint_id == entry.id
            and self.active_engine is not None
            and self.active_entry is not None
        ):
            return self.active_engine, self.active_entry

        self.unload()

        config_path = self.base_dir / entry.config_path
        weights_path = self.base_dir / entry.weights_path
        if not config_path.is_file():
            raise FileNotFoundError(f"Model config not found: {config_path}")
        if not weights_path.is_file():
            raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")

        t0 = time.perf_counter()
        with open(config_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        model_cfg = raw_cfg.get("model", raw_cfg)

        model = TransformerLM(
            vocab_size=model_cfg.get("vocab_size", 8192),
            d_model=model_cfg.get("d_model", 384),
            n_layers=model_cfg.get("n_layers", 6),
            n_heads=model_cfg.get("n_heads", 6),
            head_dim=model_cfg.get("head_dim", 64),
            intermediate_size=model_cfg.get("intermediate_size", 1024),
            max_seq_len=model_cfg.get("max_seq_len", 2304),
            norm_eps=float(model_cfg.get("norm_eps", 1e-5)),
            rope_base=float(model_cfg.get("rope", {}).get("base", 10000.0)),
            weight_tying=bool(model_cfg.get("weight_tying", True)),
            dropout=float(model_cfg.get("dropout", 0.0)),
        ).to(self.device)
        model.eval()

        CheckpointManager.load_checkpoint(
            str(weights_path),
            model=model,
            device=self.device,
            restore_rng=False,
        )
        engine = InferenceEngine(model=model, tokenizer=self.tokenizer, device=self.device)

        self.last_load_time_s = time.perf_counter() - t0
        self.active_checkpoint_id = entry.id
        self.active_entry = entry
        self.active_model = model
        self.active_engine = engine
        return engine, entry

    def get_vram_usage_mb(self) -> float:
        """Return current CUDA allocated memory in MB, or 0.0 when running on CPU."""
        if torch.cuda.is_available() and self.device.type == "cuda":
            return round(torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0), 2)
        return 0.0

