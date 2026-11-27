"""
Full Decoder-Only Transformer Language Model built completely from scratch in PyTorch.
Complies 100% with Capstone Rule: NO AutoModelForCausalLM or black-box model wrappers.

Features:
- Token embedding with optional weight tying to LM head.
- Precomputed Rotary Position Embeddings (RoPE).
- N stacked Pre-Norm TransformerBlocks (RMSNorm + Causal MHA + SwiGLU).
- Final RMSNorm and Linear LM Head.
- Shifted next-token cross-entropy loss computation (Contract A).
- Parameter counting and config serialization.
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rmsnorm import RMSNorm
from .rope import precompute_rope_freqs_cis
from .decoder import TransformerBlock


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        head_dim: int = 64,
        intermediate_size: int = 1024,
        max_seq_len: int = 2304,
        norm_eps: float = 1e-5,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        weight_tying: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.max_seq_len = max_seq_len
        self.weight_tying = weight_tying

        # 1. Token Embedding
        self.tok_embeddings = nn.Embedding(vocab_size, d_model)

        # 2. Precompute RoPE complex frequencies
        self.register_buffer(
            "freqs_cis",
            precompute_rope_freqs_cis(head_dim=head_dim, max_seq_len=max_seq_len, theta=rope_base),
            persistent=False,
        )

        # 3. Stacked Transformer Decoder Blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                head_dim=head_dim,
                intermediate_size=intermediate_size,
                max_seq_len=max_seq_len,
                norm_eps=norm_eps,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        # 4. Final RMSNorm
        self.norm = RMSNorm(d_model, eps=norm_eps)

        # 5. Output Projection (LM Head)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight initialization following LLaMA standard (before tying to avoid double init)
        self.apply(self._init_weights)

        # Optional Weight Tying (Weight sharing between embedding and head)
        if weight_tying:
            self.lm_head.weight = self.tok_embeddings.weight

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> Dict[str, int]:
        """Calculates exact total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_embedding = sum(
            p.numel() for name, p in self.named_parameters() if "tok_embeddings" not in name and "lm_head" not in name
        )
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_embedding_parameters": non_embedding,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        start_pos: int = 0,
        kv_caches: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        input_ids: [B, T]
        labels: [B, T] optional target labels (Contract A: prompt & pad = -100)
        start_pos: sequence position offset for KV cache decoding
        kv_caches: per-layer list of (k, v) caches
        """
        B, T = input_ids.shape
        assert start_pos + T <= self.max_seq_len, (
            f"Sequence position {start_pos + T} exceeds model max_seq_len ({self.max_seq_len})"
        )

        # 1. Embed tokens
        h = self.tok_embeddings(input_ids)  # [B, T, d_model]

        # 2. Pass through Decoder blocks
        new_kv_caches = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            h, new_cache = layer(
                h,
                freqs_cis=self.freqs_cis,
                start_pos=start_pos,
                kv_cache=layer_cache,
                use_cache=use_cache,
            )
            if use_cache:
                new_kv_caches.append(new_cache)

        # 3. Final layer normalization
        h = self.norm(h)

        # 4. Compute logits
        logits = self.lm_head(h)  # [B, T, vocab_size]

        # 5. Compute loss under Contract A (single causal shift)
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Guard against NaN when all shifted labels are -100
            if (shift_labels != -100).any():
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            else:
                loss = (shift_logits * 0.0).sum()

        return logits, loss, new_kv_caches
