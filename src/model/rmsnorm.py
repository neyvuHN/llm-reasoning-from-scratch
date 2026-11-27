"""
Root Mean Square Normalization (RMSNorm) implemented from scratch in PyTorch.
Formula:
    y = (x / RMS(x)) * gamma
where RMS(x) = sqrt(mean(x^2) + eps).
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        # Learnable scale parameter gamma initialized to 1.0
        self.weight = nn.Parameter(torch.ones(d_model))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., d_model]
        # Keep variance computation in float32 for numerical stability under fp16
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute norm in fp32 then cast back to input dtype
        input_dtype = x.dtype
        x_fp32 = x.float()
        normed = self._norm(x_fp32).type_as(x)
        return self.weight * normed
