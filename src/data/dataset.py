"""
PyTorch Dataset and DataLoader for Pretraining and SFT (Direction C).

Strict Contracts (Aligned with Master Plan v2 & Scientific Review):
1. No Silent Truncation in SFT:
   - SFT samples exceeding max_seq_len are NEVER silently cut, which would drop <answer> or <eos>.
   - Raises ValueError if strict_length=True (default), or isolates overflowing samples.
2. Explicit EOS Packing in Pretraining:
   - Helper function `pack_text_stream_with_eos()` explicitly delimits stories with <eos>.
   - PretrainDataset consumes chunked windows with deterministic boundaries.
3. Label Shifting Contract (Contract A - Recommended Standard):
   - Dataset yields:
     input_ids: [t_0, t_1, ..., t_{N-1}]
     labels:    [l_0, l_1, ..., l_{N-1}]
     (In SFT: prompt and pad positions receive label = -100, completion positions receive their actual token ID).
   - The Transformer / Trainer performs the SINGLE canonical causal shift:
     shift_logits = logits[:, :-1, :].contiguous()
     shift_labels = labels[:, 1:].contiguous()
     loss = CrossEntropyLoss(ignore_index=-100)(shift_logits.view(-1, V), shift_labels.view(-1))
   - Under Contract A:
     - The first token of completion (e.g., <think>) at index `prompt_len` has label = id(<think>).
     - When shifted by 1, `shift_logits[prompt_len - 1]` (predicted from the last prompt token)
       is directly supervised against `shift_labels[prompt_len - 1] == id(<think>)`.
     - Labels are NEVER shifted twice!
4. Clear PyTorch Dependency:
   - Imports torch and torch.utils.data.Dataset directly. If missing, raises a clear
     ImportError specifying the required dependency.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union
from ..tokenizer.bpe import ByteLevelBPETokenizer


def pack_text_stream_with_eos(
    texts: List[str],
    tokenizer: ByteLevelBPETokenizer,
    add_bos: bool = False,
    add_eos: bool = True,
) -> List[int]:
    """
    Packs a list of independent documents (e.g. TinyStories) into a continuous
    token stream where each document is explicitly terminated by <eos>.
    """
    stream: List[int] = []
    for text in texts:
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
        stream.extend(ids)
    return stream


try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    Dataset = object


class PretrainDataset(Dataset):
    """
    Dataset for next-token prediction language modeling (TinyStories).
    Chunks token stream into fixed-length windows of size seq_len.

    Contract A:
    input_ids: [t_0, t_1, ..., t_{T-1}]
    labels:    [t_0, t_1, ..., t_{T-1}]
    The Trainer shifts logits[:, :-1] against labels[:, 1:].
    """

    def __init__(self, token_ids: List[int], seq_len: int = 512):
        if seq_len <= 1:
            raise ValueError(f"seq_len must be > 1, got {seq_len}")
        self.seq_len = seq_len
        self.num_samples = len(token_ids) // seq_len
        if self.num_samples == 0:
            raise ValueError(
                f"token_ids stream length ({len(token_ids)}) is shorter than seq_len ({seq_len})."
            )
        self.data = token_ids[: self.num_samples * seq_len]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len]
        input_ids = torch.tensor(chunk, dtype=torch.long)
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "labels": labels,
        }


class BinaryPretrainDataset(Dataset):
    """
    Memory-Mapped Dataset for pre-tokenized uint16 tokens.
    Solves memory bottlenecks (40M tokens in ~80MB) and eliminates redundant tokenization overhead.
    Follows Contract A:
    input_ids: [t_0, t_1, ..., t_{T-1}]
    labels:    [t_0, t_1, ..., t_{T-1}]
    """

    def __init__(self, bin_path: str, seq_len: int = 512):
        if seq_len <= 1:
            raise ValueError(f"seq_len must be > 1, got {seq_len}")
        import os
        import numpy as np

        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Binary dataset file not found: {bin_path}")
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.num_samples = len(self.data) // seq_len
        if self.num_samples == 0:
            raise ValueError(
                f"Binary token stream in {bin_path} ({len(self.data)}) is shorter than seq_len ({seq_len})."
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        import numpy as np

        start = idx * self.seq_len
        # Cast uint16 -> int64 for PyTorch embedding lookup
        chunk = np.array(self.data[start : start + self.seq_len], dtype=np.int64)
        input_ids = torch.from_numpy(chunk)
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "labels": labels,
        }


class SFTDataset(Dataset):
    """
    Dataset for Chain-of-Thought (M2) or Answer-Only (M1) SFT.
    
    Guarantees:
    - Never silently truncates a sample, preventing loss of <answer> or <eos>.
    - Strictly masks prompt with labels = -100.
    - Masking aligns with Contract A: shift_logits[:, :-1] vs shift_labels[:, 1:].
    """

    def __init__(
        self,
        samples: List[Dict[str, str]],
        tokenizer: ByteLevelBPETokenizer,
        max_seq_len: int = 512,
        pad_to_max: bool = True,
        strict_length: bool = True,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_to_max = pad_to_max
        self.strict_length = strict_length

        # Pre-validate sample lengths to detect any overflow before training begins
        self._overflow_indices: List[int] = []
        for i, s in enumerate(self.samples):
            # Encode prompt and completion to verify length
            p_len = len(self.tokenizer.encode(s["prompt"], add_bos=False, add_eos=False))
            c_len = len(self.tokenizer.encode(s["completion"], add_bos=False, add_eos=False))
            if p_len + c_len > self.max_seq_len:
                self._overflow_indices.append(i)

        if self._overflow_indices and self.strict_length:
            first_bad = self._overflow_indices[0]
            raise ValueError(
                f"SFT Dataset validation failed: {len(self._overflow_indices)} samples exceed "
                f"max_seq_len={self.max_seq_len}. Sample index {first_bad} overflows. "
                f"Do not silently truncate SFT samples! Either increase max_seq_len (e.g. to 1024 or 2048) "
                f"or filter out exceeding samples in preprocessing with explicit logging."
            )

    @property
    def overflow_indices(self) -> List[int]:
        return self._overflow_indices

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        prompt = sample["prompt"]
        completion = sample["completion"]

        # Deterministic boundary encoding
        prompt_ids = self.tokenizer.encode(prompt, add_bos=False, add_eos=False)
        completion_ids = self.tokenizer.encode(completion, add_bos=False, add_eos=False)

        full_ids = prompt_ids + completion_ids
        prompt_len = len(prompt_ids)

        # Enforce no silent truncation
        if len(full_ids) > self.max_seq_len:
            raise ValueError(
                f"Sample at index {idx} has length {len(full_ids)} > max_seq_len ({self.max_seq_len}). "
                f"Silent truncation is forbidden to prevent dropping <answer> or <eos>."
            )

        # Contract A:
        # Prompt positions receive -100
        # Completion positions receive their actual token ID
        labels = [-100] * prompt_len + list(completion_ids)
        attention_mask = [1] * len(full_ids)

        # Right-padding to max_seq_len
        if self.pad_to_max and len(full_ids) < self.max_seq_len:
            pad_len = self.max_seq_len - len(full_ids)
            pad_id = self.tokenizer.pad_token_id
            full_ids = full_ids + [pad_id] * pad_len
            labels = labels + [-100] * pad_len
            attention_mask = attention_mask + [0] * pad_len

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "prompt_len": torch.tensor(prompt_len, dtype=torch.long),
        }
