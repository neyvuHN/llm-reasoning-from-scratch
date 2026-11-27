"""
Single Transformer Decoder Block with Pre-LayerNorm (RMSNorm) and Residual Connections.
Architecture:
    x = x + Attention(RMSNorm(x))
    x = x + SwiGLU(RMSNorm(x))
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn

from .rmsnorm import RMSNorm
from .attention import CausalSelfAttention
from .swiglu import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        intermediate_size: int,
        max_seq_len: int = 2304,
        norm_eps: float = 1e-5,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        
        # 1. Pre-Attention RMSNorm
        self.attn_norm = RMSNorm(d_model, eps=norm_eps)
        # 2. Causal MHA with RoPE
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        # 3. Pre-FFN RMSNorm
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        # 4. SwiGLU Feed-Forward Network
        self.ffn = SwiGLU(
            d_model=d_model,
            intermediate_size=intermediate_size,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Pre-Norm residual for Attention
        normed_attn_in = self.attn_norm(x)
        attn_out, new_kv_cache = self.attn(
            normed_attn_in,
            freqs_cis=freqs_cis,
            start_pos=start_pos,
            kv_cache=kv_cache,
            use_cache=use_cache,
        )
        x = x + attn_out

        # Pre-Norm residual for SwiGLU FFN
        x = x + self.ffn(self.ffn_norm(x))

        return x, new_kv_cache
