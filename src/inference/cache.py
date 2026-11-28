"""
KV Cache data structures and management for Transformer autoregressive decoding.
Supports per-layer Key/Value tensor caching, dynamic concatenation, length tracking,
strict shape and layer consistency validation, and memory footprint accounting.
"""

from typing import List, Optional, Tuple, Union
import torch


class KVCache:
    """
    Manages Key-Value tensor caches for all layers of a Transformer model.
    Each layer stores:
      k: [Batch_size, n_heads, seq_len, head_dim]
      v: [Batch_size, n_heads, seq_len, head_dim]
    """

    def __init__(self, n_layers: int):
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        self.n_layers = n_layers
        self._caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * n_layers
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        """Current length of cached sequence tokens."""
        return self._seq_len

    def get_layer_cache(self, layer_idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Retrieve (k, v) cache for a specific layer."""
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.n_layers - 1}]")
        return self._caches[layer_idx]

    def set_layer_cache(self, layer_idx: int, kv: Tuple[torch.Tensor, torch.Tensor]) -> None:
        """
        Update (k, v) cache for a specific layer with rigorous shape and cross-layer consistency validation.
        """
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.n_layers - 1}]")

        if not isinstance(kv, (tuple, list)) or len(kv) != 2:
            raise TypeError(f"kv must be a tuple of (k, v) tensors, got {type(kv)}")

        k, v = kv
        if not (isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
            raise TypeError(f"Both elements in kv must be torch.Tensor, got ({type(k)}, {type(v)})")

        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                f"K and V tensors must be 4D [Batch_size, n_heads, seq_len, head_dim]. Got k={k.shape}, v={v.shape}"
            )

        if k.shape != v.shape:
            raise ValueError(f"K and V shapes must be identical. Got k={k.shape} vs v={v.shape}")

        # Cross-layer consistency check with existing non-empty caches
        for idx, existing in enumerate(self._caches):
            if existing is not None and idx != layer_idx:
                ex_k, _ = existing
                if ex_k.shape[0] != k.shape[0]:
                    raise ValueError(
                        f"Batch size mismatch across layers: layer {idx} has B={ex_k.shape[0]}, "
                        f"but layer {layer_idx} has B={k.shape[0]}"
                    )
                if ex_k.shape[1] != k.shape[1]:
                    raise ValueError(
                        f"Head count mismatch across layers: layer {idx} has H={ex_k.shape[1]}, "
                        f"but layer {layer_idx} has H={k.shape[1]}"
                    )
                if ex_k.shape[2] != k.shape[2]:
                    raise ValueError(
                        f"Sequence length mismatch across layers: layer {idx} has seq_len={ex_k.shape[2]}, "
                        f"but layer {layer_idx} has seq_len={k.shape[2]}"
                    )
                if ex_k.shape[3] != k.shape[3]:
                    raise ValueError(
                        f"Head dim mismatch across layers: layer {idx} has head_dim={ex_k.shape[3]}, "
                        f"but layer {layer_idx} has head_dim={k.shape[3]}"
                    )

        self._caches[layer_idx] = (k, v)
        self._seq_len = k.shape[2]

    def to_list(self) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Convert internal storage to the list format expected by TransformerLM.forward()."""
        return self._caches

    @classmethod
    def from_list(cls, cache_list: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]) -> "KVCache":
        """
        Instantiate a KVCache from a list of per-layer (k, v) tuples.
        Validates cross-layer shape consistency.
        """
        instance = cls(len(cache_list))
        ref_shape = None
        ref_idx = None

        for idx, kv in enumerate(cache_list):
            if kv is not None:
                if not isinstance(kv, (tuple, list)) or len(kv) != 2:
                    raise TypeError(f"Item at index {idx} must be a tuple of (k, v), got {type(kv)}")
                k, v = kv
                if not (isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
                    raise TypeError(f"Tensors expected at index {idx}, got ({type(k)}, {type(v)})")
                if k.ndim != 4 or v.ndim != 4:
                    raise ValueError(f"Tensors at index {idx} must be 4D. Got k={k.shape}, v={v.shape}")
                if k.shape != v.shape:
                    raise ValueError(f"Shape mismatch at index {idx}: k={k.shape} vs v={v.shape}")

                if ref_shape is None:
                    ref_shape = k.shape
                    ref_idx = idx
                else:
                    if k.shape != ref_shape:
                        raise ValueError(
                            f"Inconsistent cache shapes between layer {ref_idx} ({ref_shape}) "
                            f"and layer {idx} ({k.shape})"
                        )

        instance._caches = list(cache_list)
        instance._seq_len = ref_shape[2] if ref_shape is not None else 0
        return instance

    def reset(self) -> None:
        """Clear all cached tensors to release GPU memory."""
        self._caches = [None] * self.n_layers
        self._seq_len = 0

    def memory_footprint_bytes(self) -> int:
        """Calculate total memory occupied by cached tensors in bytes."""
        total = 0
        for item in self._caches:
            if item is not None:
                k, v = item
                total += k.nelement() * k.element_size()
                total += v.nelement() * v.element_size()
        return total

    def memory_footprint_mb(self) -> float:
        """Calculate total memory occupied by cached tensors in megabytes (MB)."""
        return self.memory_footprint_bytes() / (1024.0 * 1024.0)

    def __len__(self) -> int:
        return self._seq_len
