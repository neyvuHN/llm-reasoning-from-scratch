"""
SwiGLU Feed-Forward Network implemented from scratch in PyTorch.
Formula:
    FFN_SwiGLU(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.intermediate_size = intermediate_size
        
        # W_gate (w1), W_up (w3), W_down (w2)
        self.w_gate = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_up = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        out = self.w_down(gate * up)
        return self.dropout(out)
