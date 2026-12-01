"""Unit tests for the 8-checkpoint registry and LazyModelManager."""

from pathlib import Path
import pytest

from src.demo.registry import (
    CHECKPOINT_CATALOG,
    COMPARISON_PRESETS,
    SAMPLE_PROBLEMS,
    get_checkpoint,
    get_cot_checkpoints,
)
from src.demo.model_manager import LazyModelManager

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_catalog_has_all_eight_models_and_files_exist():
    assert len(CHECKPOINT_CATALOG) == 8
    indices = [c.index for c in CHECKPOINT_CATALOG]
    assert indices == list(range(1, 9))

    for entry in CHECKPOINT_CATALOG:
        assert (REPO_ROOT / entry.weights_path).is_file(), f"Missing weights: {entry.weights_path}"
        assert (REPO_ROOT / entry.config_path).is_file(), f"Missing config: {entry.config_path}"
        assert get_checkpoint(entry.id) == entry
        assert get_checkpoint(entry.display_name) == entry


def test_presets_and_sample_problems_valid():
    assert len(SAMPLE_PROBLEMS) == 4
    assert set(COMPARISON_PRESETS.keys()) == {
        "preset_1_evolution",
        "preset_2_ablation",
        "preset_3_scale",
        "preset_4_custom",
    }
    for preset_ids in COMPARISON_PRESETS.values():
        for cid in preset_ids:
            get_checkpoint(cid)

    cot_entries = get_cot_checkpoints()
    assert [c.id for c in cot_entries] == ["m2_500k", "m2_math", "m2_90m"]


def test_lazy_model_manager_no_weights_at_init_and_loads_on_demand():
    manager = LazyModelManager(base_dir=REPO_ROOT, device="cpu")
    assert manager.tokenizer is not None
    assert manager.active_model is None
    assert manager.active_engine is None
    assert manager.active_checkpoint_id is None

    engine1, entry1 = manager.load("m2_500k")
    assert entry1.id == "m2_500k"
    assert manager.active_model is not None
    assert manager.last_load_time_s >= 0.0

    # Re-loading same checkpoint reuses active engine
    engine1_again, _ = manager.load("m2_500k")
    assert engine1_again is engine1

    # Switching to another checkpoint unloads previous and loads new
    engine2, entry2 = manager.load("m2_math")
    assert entry2.id == "m2_math"
    assert engine2 is not engine1
    assert manager.active_checkpoint_id == "m2_math"

    manager.unload()
    assert manager.active_model is None
    assert manager.active_engine is None
    assert manager.get_vram_usage_mb() >= 0.0

