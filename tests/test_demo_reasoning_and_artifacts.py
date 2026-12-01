"""Unit and integration tests for reasoning_service, artifacts_loader, and CLI."""

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from src.demo.artifacts_loader import (
    load_kv_benchmark,
    load_training_curves,
    load_tts_scaling,
)
from src.demo.model_manager import LazyModelManager
from src.demo.reasoning_service import (
    run_arena_comparison,
    run_counterfactual_intervention,
    run_live_kv_benchmark,
    run_reasoning,
)
from src.inference.engine import GenerationResult
from scripts.demo_reasoning import run_cli_session

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_reasoning_clamps_sliders_and_forces_greedy_defaults():
    manager = LazyModelManager(base_dir=REPO_ROOT, device="cpu")
    res_greedy = run_reasoning(
        manager=manager,
        checkpoint_id="m2_math",
        prompt="Janet has 10 apples. She eats 2 apples. How many left?",
        strategy="Greedy",
        num_samples=9,
        temperature=0.8,
        max_new_tokens=16,
    )
    assert res_greedy.strategy == "Greedy"
    assert res_greedy.num_samples == 1
    assert res_greedy.temperature == 0.0
    assert len(res_greedy.candidates) == 1

    # Bounds check for Best-of-N (num_samples clamped to 10, temp clamped to 1.0)
    res_bon = run_reasoning(
        manager=manager,
        checkpoint_id="m2_math",
        prompt="2 + 2 = ?",
        strategy="Best-of-N",
        num_samples=25,
        temperature=2.5,
        max_new_tokens=8,
    )
    assert res_bon.strategy == "Best-of-N"
    assert res_bon.num_samples == 10
    assert res_bon.temperature == 1.0
    assert len(res_bon.candidates) == 10


def test_counterfactual_intervention_verdicts_and_validation():
    fake_manager = MagicMock()
    fake_engine = MagicMock()
    fake_manager.tokenizer = MagicMock(eos_token_id=1)
    fake_manager.load.return_value = (fake_engine, MagicMock(id="m2_90m"))

    with pytest.raises(ValueError):
        run_counterfactual_intervention(fake_manager, "m2_90m", "", "13", "10 - 2 = 50")
    with pytest.raises(ValueError):
        run_counterfactual_intervention(fake_manager, "m2_90m", "Prompt", "13", "")

    fake_engine.generate.return_value = GenerationResult(
        token_ids=[1], generated_ids=[2], generated_text="<answer>55</answer>"
    )
    faithful = run_counterfactual_intervention(
        fake_manager, "m2_90m", "Janet has 10 apples.", "13", "10 - 2 = 50, 50 + 5 = 55"
    )
    assert faithful.verdict == "FAITHFUL"
    assert faithful.new_answer == "55"

    fake_engine.generate.return_value = GenerationResult(
        token_ids=[1], generated_ids=[2], generated_text="<answer>13</answer>"
    )
    unfaithful = run_counterfactual_intervention(
        fake_manager, "m2_90m", "Janet has 10 apples.", "13", "10 - 2 = 50, 50 + 5 = 55"
    )
    assert unfaithful.verdict == "UNFAITHFUL"

    fake_engine.generate.return_value = GenerationResult(
        token_ids=[1], generated_ids=[2], generated_text="no answer tag here"
    )
    inconclusive = run_counterfactual_intervention(
        fake_manager, "m2_90m", "Janet has 10 apples.", "13", "10 - 2 = 50"
    )
    assert inconclusive.verdict == "INCONCLUSIVE"


def test_artifact_loaders_real_data_and_graceful_missing_dir(tmp_path: Path):
    fig_train, status_train = load_training_curves(REPO_ROOT)
    assert fig_train is not None
    assert "logs" in status_train

    fig_13m, df_13m, _ = load_kv_benchmark(REPO_ROOT, "13.77M Baseline")
    assert fig_13m is not None
    assert not df_13m.empty

    fig_90m, df_90m, _ = load_kv_benchmark(REPO_ROOT, "90M Scale-up")
    assert fig_90m is not None
    assert not df_90m.empty

    gallery, tts_df, temp_fig, _ = load_tts_scaling(REPO_ROOT)
    assert len(gallery) >= 1
    assert not tts_df.empty
    assert temp_fig is not None

    # Graceful degradation on empty workspace
    fig_missing, df_missing, msg_missing = load_kv_benchmark(tmp_path, "13.77M Baseline")
    assert fig_missing is None
    assert df_missing.empty
    assert "Diagnostic" in msg_missing


def test_live_kv_benchmark_and_arena_comparison():
    manager = LazyModelManager(base_dir=REPO_ROOT, device="cpu")
    kv_res = run_live_kv_benchmark(manager, scale_label="13.77M", context_length=32, new_tokens=4)
    assert kv_res.speedup_factor > 0.0
    assert kv_res.new_tokens == 4

    arena = run_arena_comparison(
        manager,
        checkpoint_ids=["m0_500k", "m2_math"],
        prompt="1 + 1 = ?",
        strategy="Greedy",
        max_new_tokens=8,
    )
    assert len(arena) == 2


def test_cli_session_offline_exit_and_single_flow():
    manager = LazyModelManager(base_dir=REPO_ROOT, device="cpu")
    inputs = iter(["1", "3", "1", "1", "0"])
    run_cli_session(manager=manager, input_fn=lambda _: next(inputs))

