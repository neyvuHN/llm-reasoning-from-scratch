"""
Autoregressive Inference Engine for TransformerLM.
Supports:
- Prefill phase (full prompt) and Decode phase (token-by-token)
- KV Cache ON and OFF
- Greedy decoding and Temperature sampling with Top-k and Top-p (Nucleus)
- EOS and custom stop token stopping
- Detailed latency, throughput (tokens/s), TTFT, TPOT, and VRAM profiling
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import time
import torch
import torch.nn.functional as F

from src.model.transformer import TransformerLM
from src.inference.cache import KVCache


@dataclass
class GenerationConfig:
    """Hyperparameters and configuration for text generation."""
    max_new_tokens: int = 256
    use_cache: bool = True
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: Optional[int] = None
    do_sample: bool = True
    eos_token_id: Optional[int] = None
    stop_token_ids: Optional[List[int]] = None
    pad_token_id: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self):
        if self.temperature <= 0.0:
            self.do_sample = False
        if self.stop_token_ids is None:
            self.stop_token_ids = []
        if self.eos_token_id is not None and self.eos_token_id not in self.stop_token_ids:
            self.stop_token_ids.append(self.eos_token_id)


@dataclass
class GenerationResult:
    """Output container for generated sequence and performance profiling metrics."""
    token_ids: List[int]
    generated_ids: List[int]
    text: Optional[str] = None
    generated_text: Optional[str] = None
    prompt_length: int = 0
    num_generated_tokens: int = 0
    ttft_s: float = 0.0
    prefill_latency_s: float = 0.0
    decode_latency_s: float = 0.0
    total_latency_s: float = 0.0
    tpot_s: float = 0.0
    throughput_tokens_per_s: float = 0.0
    peak_vram_mb: float = 0.0
    used_cache: bool = True
    stop_reason: str = "max_new_tokens"

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging and CSV export."""
        return {
            "prompt_length": self.prompt_length,
            "num_generated_tokens": self.num_generated_tokens,
            "ttft_ms": round(self.ttft_s * 1000.0, 3),
            "prefill_latency_ms": round(self.prefill_latency_s * 1000.0, 3),
            "decode_latency_ms": round(self.decode_latency_s * 1000.0, 3),
            "total_latency_ms": round(self.total_latency_s * 1000.0, 3),
            "tpot_ms": round(self.tpot_s * 1000.0, 3),
            "throughput_tokens_per_s": round(self.throughput_tokens_per_s, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "used_cache": self.used_cache,
            "stop_reason": self.stop_reason,
        }


class InferenceEngine:
    """
    Pure PyTorch Autoregressive Inference Engine.
    Executes prefill and decode loops with explicit KV Cache control.
    """

    def __init__(
        self,
        model: TransformerLM,
        tokenizer: Optional[Any] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        if device is None:
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)
            self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _sample_token(
        logits: torch.Tensor,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: Optional[int] = None,
        do_sample: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Samples next token ID from logits tensor [B, vocab_size].
        Supports Greedy (argmax) and Temperature + Top-k + Top-p (Nucleus) sampling.
        """
        if not do_sample or temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        # Scale logits by temperature
        scaled_logits = logits / max(temperature, 1e-6)

        # 1. Top-k filtering
        if top_k is not None and top_k > 0:
            top_k = min(top_k, scaled_logits.size(-1))
            val, _ = torch.topk(scaled_logits, top_k, dim=-1)
            min_val = val[:, -1].unsqueeze(-1)
            scaled_logits = torch.where(scaled_logits < min_val, torch.full_like(scaled_logits, float("-inf")), scaled_logits)

        # 2. Top-p (Nucleus) filtering
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Shift the indices to the right to keep also the first token above the threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            # Scatter back to original indices
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            scaled_logits = scaled_logits.masked_fill(indices_to_remove, float("-inf"))

        # 3. Softmax & Categorical sampling
        probs = F.softmax(scaled_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1, generator=generator)
        return next_token

    def generate(
        self,
        prompt: Union[str, List[int], torch.Tensor],
        config: Optional[GenerationConfig] = None,
        return_stats: bool = True,
        **kwargs,
    ) -> GenerationResult:
        """
        Generates sequence autoregressively from a given prompt.
        """
        if config is None:
            config = GenerationConfig(**kwargs)

        # Handle RNG generator for reproducible sampling
        generator = None
        if config.seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(config.seed)

        # Resolve prompt to 2D Tensor [1, T]
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Tokenizer must be provided when prompt is a string!")
            prompt_token_ids = self.tokenizer.encode(prompt)
            input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.device)
        elif isinstance(prompt, list):
            prompt_token_ids = list(prompt)
            input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.device)
        elif isinstance(prompt, torch.Tensor):
            if prompt.dim() == 1:
                prompt_token_ids = prompt.tolist()
                input_ids = prompt.unsqueeze(0).to(self.device)
            else:
                prompt_token_ids = prompt[0].tolist()
                input_ids = prompt.to(self.device)
        else:
            raise TypeError(f"Unsupported prompt type: {type(prompt)}")

        prompt_len = input_ids.shape[1]
        if prompt_len == 0:
            raise ValueError("Prompt must contain at least one token.")
        if prompt_len >= self.model.max_seq_len:
            raise ValueError(
                f"Prompt length ({prompt_len}) exceeds model max_seq_len ({self.model.max_seq_len})"
            )

        # Set up memory tracking
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        start_total_time = time.perf_counter()
        generated_tokens: List[int] = []
        stop_reason = "max_new_tokens"

        # =====================================================================
        # 1. PREFILL PHASE (Full Prompt)
        # =====================================================================
        start_prefill = time.perf_counter()
        if is_cuda:
            torch.cuda.synchronize(self.device)

        kv_caches = None
        with torch.no_grad():
            if config.use_cache:
                logits, _, kv_caches = self.model(
                    input_ids,
                    start_pos=0,
                    kv_caches=None,
                    use_cache=True,
                )
            else:
                logits, _, _ = self.model(
                    input_ids,
                    start_pos=0,
                    kv_caches=None,
                    use_cache=False,
                )

        if is_cuda:
            torch.cuda.synchronize(self.device)
        prefill_end_time = time.perf_counter()
        prefill_latency = prefill_end_time - start_prefill

        # Sample first token
        last_logits = logits[:, -1, :]  # [1, vocab_size]
        first_token = self._sample_token(
            last_logits,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            do_sample=config.do_sample,
            generator=generator,
        )

        ttft_s = time.perf_counter() - start_total_time
        curr_token_id = first_token.item()
        generated_tokens.append(curr_token_id)

        # Sequence tensor to maintain full output sequence
        full_sequence = torch.cat([input_ids, first_token], dim=-1)

        # Check immediate stop condition on first token
        if config.stop_token_ids and curr_token_id in config.stop_token_ids:
            stop_reason = "stop_token"

        # =====================================================================
        # 2. DECODE PHASE (Token-by-Token Autoregressive Loop)
        # =====================================================================
        start_decode = time.perf_counter()
        curr_token_tensor = first_token  # [1, 1]

        if stop_reason != "stop_token":
            with torch.no_grad():
                for step in range(1, config.max_new_tokens):
                    current_len = prompt_len + len(generated_tokens)
                    if current_len >= self.model.max_seq_len:
                        stop_reason = "context_limit_reached"
                        break

                    if config.use_cache:
                        # Feed ONLY the single newly generated token with start_pos offset
                        logits, _, kv_caches = self.model(
                            curr_token_tensor,
                            start_pos=current_len - 1,
                            kv_caches=kv_caches,
                            use_cache=True,
                        )
                    else:
                        # Feed the ENTIRE sequence generated so far
                        logits, _, _ = self.model(
                            full_sequence,
                            start_pos=0,
                            kv_caches=None,
                            use_cache=False,
                        )

                    next_token = self._sample_token(
                        logits[:, -1, :],
                        temperature=config.temperature,
                        top_p=config.top_p,
                        top_k=config.top_k,
                        do_sample=config.do_sample,
                        generator=generator,
                    )

                    token_id = next_token.item()
                    generated_tokens.append(token_id)
                    curr_token_tensor = next_token
                    full_sequence = torch.cat([full_sequence, next_token], dim=-1)

                    if config.stop_token_ids and token_id in config.stop_token_ids:
                        stop_reason = "stop_token"
                        break

        if is_cuda:
            torch.cuda.synchronize(self.device)
        end_decode = time.perf_counter()
        total_latency = end_decode - start_total_time
        decode_latency = end_decode - start_decode

        # Calculate performance metrics
        num_gen = len(generated_tokens)
        tpot_s = (decode_latency / max(num_gen - 1, 1)) if num_gen > 1 else prefill_latency
        throughput = num_gen / total_latency if total_latency > 0.0 else 0.0

        peak_vram_mb = 0.0
        if is_cuda:
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)

        # Decode texts if tokenizer is available
        full_text = None
        gen_text = None
        all_token_ids = full_sequence[0].tolist()
        if self.tokenizer is not None:
            try:
                full_text = self.tokenizer.decode(all_token_ids)
                gen_text = self.tokenizer.decode(generated_tokens)
            except Exception:
                pass

        return GenerationResult(
            token_ids=all_token_ids,
            generated_ids=generated_tokens,
            text=full_text,
            generated_text=gen_text,
            prompt_length=prompt_len,
            num_generated_tokens=num_gen,
            ttft_s=ttft_s,
            prefill_latency_s=prefill_latency,
            decode_latency_s=decode_latency,
            total_latency_s=total_latency,
            tpot_s=tpot_s,
            throughput_tokens_per_s=throughput,
            peak_vram_mb=peak_vram_mb,
            used_cache=config.use_cache,
            stop_reason=stop_reason,
        )
