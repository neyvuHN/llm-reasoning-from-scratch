from .prepare_data import (
    parse_gsm8k_answer,
    compute_content_hash,
    format_cot_example,
    format_answer_only_example,
    prepare_datasets,
)

# PretrainDataset and SFTDataset require PyTorch
try:
    from .dataset import PretrainDataset, BinaryPretrainDataset, SFTDataset, pack_text_stream_with_eos
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    PretrainDataset = None
    BinaryPretrainDataset = None
    SFTDataset = None
    pack_text_stream_with_eos = None

__all__ = [
    "parse_gsm8k_answer",
    "compute_content_hash",
    "format_cot_example",
    "format_answer_only_example",
    "prepare_datasets",
    "PretrainDataset",
    "BinaryPretrainDataset",
    "SFTDataset",
    "pack_text_stream_with_eos",
]
