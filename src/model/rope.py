"""
Rotary Position Embedding (RoPE) implemented from scratch in PyTorch.
Applies rotation to Query and Key tensors based on token sequence positions.
Supports position offsets for autoregressive generation and dynamic KV Cache.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


def precompute_rope_freqs_cis(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Precomputes complex exponential frequencies: cos + i*sin.
    freqs: [max_seq_len, head_dim // 2]
    """
    assert head_dim % 2 == 0, "head_dim must be divisible by 2 for RoPE"
    # dim = 0, 2, 4, ..., head_dim - 2
    dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    freqs = 1.0 / (theta ** (dim_indices / head_dim))
    # positions: [max_seq_len]
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    # outer product: [max_seq_len, head_dim // 2]
    freqs_matrix = torch.outer(t, freqs)
    # Polar representation: [max_seq_len, head_dim // 2]
    freqs_cis = torch.polar(torch.ones_like(freqs_matrix), freqs_matrix)
    return freqs_cis


def apply_rope(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """
    Applies rotary embeddings to input tensor x: [B, num_heads, seq_len, head_dim].
    freqs_cis: [max_seq_len, head_dim // 2]
    start_pos: offset for KV cache decode steps
    """
    # x shape: [B, H, T, D]
    B, H, T, D = x.shape
    # Reshape x to complex pairs: [B, H, T, D // 2]
    x_complex = torch.view_as_complex(x.float().reshape(B, H, T, -1, 2))
    # Slice freqs_cis for current positions: [T, D // 2]
    freqs_slice = freqs_cis[start_pos : start_pos + T]
    # Reshape freqs_slice for broadcasting: [1, 1, T, D // 2]
    freqs_slice = freqs_slice.view(1, 1, T, -1)
    # Complex multiplication (rotation in 2D planes)
    x_rotated_complex = x_complex * freqs_slice
    # Reshape back to real: [B, H, T, D]
    x_out = torch.view_as_real(x_rotated_complex).reshape(B, H, T, D)
    return x_out.type_as(x)
