"""
KV Cache data structures and management for Transformer autoregressive decoding.
Supports per-layer Key/Value tensor caching, dynamic concatenation, length tracking,
and memory footprint accounting.
"""

from typing import List, Optional, Tuple
import torch


class KVCache:
    """
    Manages Key-Value tensor caches for all layers of a Transformer model.
    Each layer stores:
      k: [Batch_size, n_heads, seq_len, head_dim]
      v: [Batch_size, n_heads, seq_len, head_dim]
    """

    def __init__(self, n_layers: int):
        self.n_layers = n_layers
        self._caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * n_layers
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        """Current length of cached sequence tokens."""
        return self._seq_len

    def get_layer_cache(self, layer_idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Retrieve (k, v) cache for a specific layer."""
        return self._caches[layer_idx]

    def set_layer_cache(self, layer_idx: int, kv: Tuple[torch.Tensor, torch.Tensor]) -> None:
        """Update (k, v) cache for a specific layer and update sequence length."""
        self._caches[layer_idx] = kv
        # All layers must be synchronized on sequence length
        self._seq_len = kv[0].shape[2]

    def to_list(self) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Convert internal storage to the list format expected by TransformerLM.forward()."""
        return self._caches

    @classmethod
    def from_list(cls, cache_list: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]) -> "KVCache":
        """Instantiate a KVCache from a list of per-layer (k, v) tuples."""
        instance = cls(len(cache_list))
        instance._caches = list(cache_list)
        for kv in cache_list:
            if kv is not None:
                instance._seq_len = kv[0].shape[2]
                break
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
