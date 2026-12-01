"""Registry of all 8 trained checkpoints, 4 Arena presets, and 4 sample GSM8K problems."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CheckpointEntry:
    """Metadata for a registered Capstone model checkpoint."""

    id: str
    index: int
    display_name: str
    lineage: str  # "500k" | "math" | "90m"
    stage: str  # "M0 Base" | "M1 AO" | "M2 CoT"
    scale_label: str  # "13.77M" | "90M"
    supports_cot: bool
    weights_path: str
    config_path: str


CHECKPOINT_CATALOG: List[CheckpointEntry] = [
    CheckpointEntry(
        id="m0_500k",
        index=1,
        display_name="[1] M0 500k (Base Pretrained — Thuần TinyStories)",
        lineage="500k",
        stage="M0 Base",
        scale_label="13.77M",
        supports_cot=False,
        weights_path="checkpoints/pretrain_M0_basemodels/best_m0_500k_weights.pt",
        config_path="configs/model.yaml",
    ),
    CheckpointEntry(
        id="m1_500k",
        index=2,
        display_name="[2] M1 500k (Answer-Only SFT)",
        lineage="500k",
        stage="M1 AO",
        scale_label="13.77M",
        supports_cot=False,
        weights_path="checkpoints/sft_M1_checkpoints/sft_ao_m0_500k_weights.pt",
        config_path="configs/model.yaml",
    ),
    CheckpointEntry(
        id="m2_500k",
        index=3,
        display_name="[3] M2 500k (Chain-of-Thought SFT)",
        lineage="500k",
        stage="M2 CoT",
        scale_label="13.77M",
        supports_cot=True,
        weights_path="checkpoints/sft_M2_checkpoints/sft_cot_m0_500k_best_weights.pt",
        config_path="configs/model.yaml",
    ),
    CheckpointEntry(
        id="m0_math",
        index=4,
        display_name="[4] M0 Math (Base Pretrained with Orca-Math)",
        lineage="math",
        stage="M0 Base",
        scale_label="13.77M",
        supports_cot=False,
        weights_path="checkpoints/pretrain_M0_basemodels/best_m0_math_weights.pt",
        config_path="configs/model.yaml",
    ),
    CheckpointEntry(
        id="m1_math",
        index=5,
        display_name="[5] M1 Math (Answer-Only SFT)",
        lineage="math",
        stage="M1 AO",
        scale_label="13.77M",
        supports_cot=False,
        weights_path="checkpoints/sft_M1_checkpoints/sft_ao_m0_math_best_weights.pt",
        config_path="configs/model.yaml",
    ),
    CheckpointEntry(
        id="m2_math",
        index=6,
        display_name="[6] M2 Math (Chain-of-Thought SFT)",
        lineage="math",
        stage="M2 CoT",
        scale_label="13.77M",
        supports_cot=True,
        weights_path="checkpoints/sft_M2_checkpoints/sft_cot_m0_math_best_weights.pt",
        config_path="configs/model.yaml",
    ),
    CheckpointEntry(
        id="m0_90m",
        index=7,
        display_name="[7] M0 90M Base (Joint Pretrained, chưa SFT CoT)",
        lineage="90m",
        stage="M0 Base",
        scale_label="90M",
        supports_cot=False,
        weights_path="checkpoints/pretrain_M0_basemodels/best_m0_90m_weights.pt",
        config_path="configs/model_90m.yaml",
    ),
    CheckpointEntry(
        id="m2_90m",
        index=8,
        display_name="[8] M2 90M SFT (Chain-of-Thought CoT — Bản Tinh Hoa Nhất)",
        lineage="90m",
        stage="M2 CoT",
        scale_label="90M",
        supports_cot=True,
        weights_path="checkpoints/sft_M2_checkpoints/best_m2_90m_weights.pt",
        config_path="configs/model_90m.yaml",
    ),
]

_CHECKPOINTS_BY_ID: Dict[str, CheckpointEntry] = {c.id: c for c in CHECKPOINT_CATALOG}
_CHECKPOINTS_BY_DISPLAY: Dict[str, CheckpointEntry] = {
    c.display_name: c for c in CHECKPOINT_CATALOG
}

COMPARISON_PRESETS: Dict[str, List[str]] = {
    "preset_1_evolution": ["m0_math", "m1_math", "m2_math", "m2_90m"],
    "preset_2_ablation": ["m2_500k", "m2_math"],
    "preset_3_scale": ["m2_math", "m0_90m", "m2_90m"],
    "preset_4_custom": ["m2_500k", "m2_math", "m2_90m"],
}

SAMPLE_PROBLEMS: List[Dict[str, str]] = [
    {
        "title": "1. Bài toán kinh điển của Janet (Phép trừ & cộng)",
        "prompt": (
            "Janet has 10 apples. She eats 2 apples and buys 5 more apples. "
            "How many apples does Janet have now?"
        ),
        "reference_answer": "13",
    },
    {
        "title": "2. Mua sắm nhiều bước (Phép nhân & trừ)",
        "prompt": (
            "Tom buys 4 notebooks at $3 each and 2 pens at $2 each. "
            "If he pays with a $20 bill, how much change does he get back?"
        ),
        "reference_answer": "4",
    },
    {
        "title": "3. Tốc độ & Quãng đường (Phép nhân & cộng)",
        "prompt": (
            "A train travels at 60 miles per hour for 3 hours, then slows down "
            "to 40 miles per hour for 2 hours. What is the total distance traveled?"
        ),
        "reference_answer": "260",
    },
    {
        "title": "4. Chia đều & Phần dư (Bài toán nhiều bước)",
        "prompt": (
            "A bakery bakes 48 cookies in the morning and 36 cookies in the afternoon. "
            "They pack all cookies into boxes of 12. How many boxes do they fill?"
        ),
        "reference_answer": "7",
    },
]


def get_checkpoint(identifier: str) -> CheckpointEntry:
    """Resolve a CheckpointEntry by either its short `id` or `display_name`."""
    if identifier in _CHECKPOINTS_BY_ID:
        return _CHECKPOINTS_BY_ID[identifier]
    if identifier in _CHECKPOINTS_BY_DISPLAY:
        return _CHECKPOINTS_BY_DISPLAY[identifier]
    raise KeyError(f"Unknown checkpoint identifier: {identifier!r}")


def get_cot_checkpoints() -> List[CheckpointEntry]:
    """Return checkpoints that support Chain-of-Thought (<think>/<answer>) generation."""
    return [c for c in CHECKPOINT_CATALOG if c.supports_cot]

