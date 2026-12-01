"""Shared demo service layer for the Capstone Gradio Dashboard and Offline CLI."""

from .registry import (
    CHECKPOINT_CATALOG,
    COMPARISON_PRESETS,
    SAMPLE_PROBLEMS,
    CheckpointEntry,
    get_checkpoint,
)
from .model_manager import LazyModelManager

__all__ = [
    "CHECKPOINT_CATALOG",
    "COMPARISON_PRESETS",
    "SAMPLE_PROBLEMS",
    "CheckpointEntry",
    "LazyModelManager",
    "get_checkpoint",
]

