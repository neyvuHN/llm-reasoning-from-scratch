"""
Multi-Head Causal Self-Attention with Rotary Position Embeddings (RoPE).
Implemented with pure tensor operations (no blackbox HuggingFace wrappers).
Supports training mode (full causal mask) and inference mode with dynamic KV Cache.
"""

from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int = 2304,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.scale = 1.0 / math.sqrt(head_dim)

        # Q, K, V projections (without bias for modern LLM architecture)
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

        self.dropout_p = dropout
        self.attn_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.resid_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Lower-triangular causal mask buffer
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        x: [B, T, d_model]
        freqs_cis: precomputed RoPE frequencies
        start_pos: sequence offset for KV caching during autoregressive generation
        kv_cache: optional (k_cache, v_cache) from previous steps
        """
        B, T, _ = x.shape

        # 1. Project Q, K, V -> [B, T, n_heads * head_dim]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Reshape into multi-head tensor: [B, n_heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE to Query and Key
        q = apply_rope(q, freqs_cis, start_pos=start_pos)
        k = apply_rope(k, freqs_cis, start_pos=start_pos)

        # 4. Dynamic KV Cache management for autoregressive inference
        new_kv_cache = None
        if kv_cache is not None:
            if not use_cache:
                raise ValueError("KV cache requires use_cache=True")
            prev_k, prev_v = kv_cache
            if prev_k.shape[2] != start_pos:
                raise ValueError(
                    f"KV cache length ({prev_k.shape[2]}) does not match start_pos ({start_pos})"
                )
            if prev_k.shape != prev_v.shape:
                raise ValueError(
                    f"K/V cache shapes must match, got {prev_k.shape} vs {prev_v.shape}"
                )
            # Concatenate along sequence dimension T
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        elif start_pos != 0:
            raise ValueError(f"Non-zero start_pos ({start_pos}) requires KV cache")

        if use_cache:
            new_kv_cache = (k, v)

        # Total key/value sequence length
        T_kv = k.shape[2]

        # 5. Scaled dot-product attention
        # scores: [B, n_heads, T_q, T_kv]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal masking
        if T > 1:
            # During prefill or parallel training: enforce strict causal mask
            # Ensure mask slice matches T_q and T_kv
            mask_slice = self.causal_mask[:, :, start_pos : start_pos + T, :T_kv]
            scores = scores.masked_fill(~mask_slice, float("-inf"))

        # Compute softmax over key dimension
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).type_as(scores)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum: [B, n_heads, T, head_dim]
        context = torch.matmul(attn_weights, v)

        # 6. Recombine heads: [B, T, n_heads * head_dim] -> [B, T, d_model]
        context = context.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.resid_dropout(self.out_proj(context))

        return output, new_kv_cache
