"""
Autoregressive Inference Engine for TransformerLM.
Supports:
- Prefill phase (full prompt) and Decode phase (token-by-token)
- KV Cache ON and OFF
- Greedy decoding and Temperature sampling with Top-k and Top-p (Nucleus)
- EOS, tokenizer EOS auto-detection, and custom stop token stopping
- Robust validation of batch sizes, tensor shapes, and generation parameters
- Optimized decode loop avoiding redundant tensor allocations when Cache ON
- Granular profiling: TTFT, TPOT, Decode Throughput, E2E Throughput, and VRAM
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
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.temperature == 0.0:
            self.do_sample = False
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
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
    throughput_tokens_per_s: float = 0.0  # End-to-end throughput
    e2e_throughput_tokens_per_s: float = 0.0
    decode_throughput_tokens_per_s: float = 0.0
    peak_vram_mb: float = 0.0
    used_cache: bool = True
    stop_reason: str = "max_new_tokens"

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging, benchmarking, and CSV export."""
        return {
            "prompt_length": self.prompt_length,
            "num_generated_tokens": self.num_generated_tokens,
            "ttft_ms": round(self.ttft_s * 1000.0, 3),
            "prefill_latency_ms": round(self.prefill_latency_s * 1000.0, 3),
            "decode_latency_ms": round(self.decode_latency_s * 1000.0, 3),
            "total_latency_ms": round(self.total_latency_s * 1000.0, 3),
            "tpot_ms": round(self.tpot_s * 1000.0, 3),
            "throughput_tokens_per_s": round(self.throughput_tokens_per_s, 2),
            "e2e_throughput_tokens_per_s": round(self.e2e_throughput_tokens_per_s, 2),
            "decode_throughput_tokens_per_s": round(self.decode_throughput_tokens_per_s, 2),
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
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Samples next token ID from logits tensor [B, vocab_size].
        Supports Greedy (argmax) and Temperature + Top-k + Top-p (Nucleus) sampling.
        Optionally masks pad_token_id to prevent producing padding tokens during generation.
        """
        scaled_logits = logits.clone()

        # Suppress pad_token_id if specified
        if pad_token_id is not None and 0 <= pad_token_id < scaled_logits.size(-1):
            scaled_logits[:, pad_token_id] = float("-inf")

        if not do_sample or temperature <= 0.0:
            return torch.argmax(scaled_logits, dim=-1, keepdim=True)

        # Scale logits by temperature
        scaled_logits = scaled_logits / max(temperature, 1e-6)

        # 1. Top-k filtering
        if top_k is not None and top_k > 0:
            top_k_val = min(top_k, scaled_logits.size(-1))
            val, _ = torch.topk(scaled_logits, top_k_val, dim=-1)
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
        Validates batch size, bounds, and generation parameters.
        """
        if config is None:
            config = GenerationConfig(**kwargs)

        # Automatically adopt EOS and PAD token IDs from tokenizer if not explicitly configured
        if self.tokenizer is not None:
            if config.eos_token_id is None and hasattr(self.tokenizer, "eos_token_id"):
                tok_eos = self.tokenizer.eos_token_id
                if tok_eos is not None:
                    config.eos_token_id = tok_eos
                    if tok_eos not in config.stop_token_ids:
                        config.stop_token_ids.append(tok_eos)

            if config.pad_token_id is None and hasattr(self.tokenizer, "pad_token_id"):
                config.pad_token_id = self.tokenizer.pad_token_id

        # Resolve prompt to 2D Tensor [1, T] with rigorous input validation
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Tokenizer must be provided when prompt is a string!")
            prompt_token_ids = self.tokenizer.encode(prompt)
            input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.device)
        elif isinstance(prompt, list):
            prompt_token_ids = list(prompt)
            input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.device)
        elif isinstance(prompt, torch.Tensor):
            if prompt.ndim == 1:
                prompt_token_ids = prompt.tolist()
                input_ids = prompt.unsqueeze(0).to(self.device)
            elif prompt.ndim == 2:
                if prompt.shape[0] != 1:
                    raise ValueError(
                        f"InferenceEngine currently supports single-sequence inference (batch_size=1). "
                        f"Got input tensor with shape {prompt.shape}"
                    )
                prompt_token_ids = prompt[0].tolist()
                input_ids = prompt.to(self.device)
            else:
                raise ValueError(f"Prompt tensor must be 1D or 2D [1, T]. Got {prompt.ndim}D tensor.")
        else:
            raise TypeError(f"Unsupported prompt type: {type(prompt)}")

        # Validate prompt length
        prompt_len = input_ids.shape[1]
        if prompt_len == 0:
            raise ValueError("Prompt must contain at least one token.")
        if prompt_len >= self.model.max_seq_len:
            raise ValueError(
                f"Prompt length ({prompt_len}) exceeds model max_seq_len ({self.model.max_seq_len}). "
                f"At least 1 position must be available to generate a new token."
            )

        # Validate token IDs are within valid vocabulary bounds [0, vocab_size - 1]
        for tid in prompt_token_ids:
            if not (0 <= tid < self.model.vocab_size):
                raise ValueError(
                    f"Token ID {tid} is out of vocabulary bounds [0, {self.model.vocab_size - 1}]"
                )

        # Handle edge case: max_new_tokens == 0 returns immediately without generating tokens
        if config.max_new_tokens == 0:
            full_text = None
            if self.tokenizer is not None:
                try:
                    full_text = self.tokenizer.decode(prompt_token_ids)
                except Exception:
                    pass
            return GenerationResult(
                token_ids=prompt_token_ids,
                generated_ids=[],
                text=full_text,
                generated_text="",
                prompt_length=prompt_len,
                num_generated_tokens=0,
                ttft_s=0.0,
                prefill_latency_s=0.0,
                decode_latency_s=0.0,
                total_latency_s=0.0,
                tpot_s=0.0,
                throughput_tokens_per_s=0.0,
                e2e_throughput_tokens_per_s=0.0,
                decode_throughput_tokens_per_s=0.0,
                peak_vram_mb=0.0,
                used_cache=config.use_cache,
                stop_reason="max_new_tokens",
            )

        # Handle RNG generator for reproducible sampling
        generator = None
        if config.seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(config.seed)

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
            pad_token_id=config.pad_token_id,
        )

        # Ensure first token is synchronized and read to CPU before measuring TTFT
        if is_cuda:
            torch.cuda.synchronize(self.device)
        curr_token_id = first_token.item()
        ttft_s = time.perf_counter() - start_total_time
        generated_tokens.append(curr_token_id)

        # Only maintain full_sequence tensor if Cache is OFF (to avoid redundant allocations)
        full_sequence = None
        if not config.use_cache:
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
                        pad_token_id=config.pad_token_id,
                    )

                    token_id = next_token.item()
                    generated_tokens.append(token_id)
                    curr_token_tensor = next_token

                    # Only update tensor concatenation when Cache OFF
                    if not config.use_cache:
                        full_sequence = torch.cat([full_sequence, next_token], dim=-1)

                    if config.stop_token_ids and token_id in config.stop_token_ids:
                        stop_reason = "stop_token"
                        break

        if is_cuda:
            torch.cuda.synchronize(self.device)
        end_decode = time.perf_counter()
        total_latency = end_decode - start_total_time
        decode_latency = end_decode - start_decode if len(generated_tokens) > 1 else 0.0

        # Calculate performance metrics cleanly separated
        num_gen = len(generated_tokens)
        if num_gen > 1:
            tpot_s = decode_latency / (num_gen - 1)
            decode_throughput = (num_gen - 1) / decode_latency if decode_latency > 0.0 else 0.0
        else:
            tpot_s = 0.0
            decode_throughput = 0.0

        e2e_throughput = num_gen / total_latency if total_latency > 0.0 else 0.0

        peak_vram_mb = 0.0
        if is_cuda:
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)

        # Assemble full token sequence
        all_token_ids = prompt_token_ids + generated_tokens

        # Decode texts if tokenizer is available
        full_text = None
        gen_text = None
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
            throughput_tokens_per_s=e2e_throughput,
            e2e_throughput_tokens_per_s=e2e_throughput,
            decode_throughput_tokens_per_s=decode_throughput,
            peak_vram_mb=peak_vram_mb,
            used_cache=config.use_cache,
            stop_reason=stop_reason,
        )


@torch.no_grad()
def verify_cache_equivalence(
    model: TransformerLM,
    input_ids: torch.Tensor,
    steps: int = 16,
) -> Tuple[float, List[float], bool]:
    """
    Rigorously verifies step-by-step numerical equivalence between KV Cache ON and KV Cache OFF.
    Evaluates:
    1. Prefill phase logits (step 0).
    2. Every individual Decode phase step (steps 1..steps-1).
    3. Greedy token match across all steps.

    Returns:
        max_diff (float): The overall maximum absolute difference between logits across all steps and vocabulary.
        step_diffs (List[float]): The max absolute difference at each step.
        tokens_match (bool): Whether 100% of generated greedy tokens match between ON and OFF.
    """
    model.eval()
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    prompt_len = input_ids.shape[1]
    if prompt_len + steps > model.max_seq_len:
        raise ValueError(
            f"prompt_len ({prompt_len}) + steps ({steps}) exceeds model max_seq_len ({model.max_seq_len})"
        )

    max_diff = 0.0
    step_diffs: List[float] = []
    tokens_on: List[int] = []
    tokens_off: List[int] = []

    full_seq = input_ids.clone()
    curr_input = input_ids
    kv_caches = None

    for step in range(steps):
        if step == 0:
            # Prefill phase
            logits_on, _, kv_caches = model(curr_input, start_pos=0, use_cache=True)
            logits_off, _, _ = model(full_seq, start_pos=0, kv_caches=None, use_cache=False)
        else:
            # Decode phase: feed single new token with start_pos offset for Cache ON
            start_pos = full_seq.shape[1] - 1
            logits_on, _, kv_caches = model(
                curr_input, start_pos=start_pos, kv_caches=kv_caches, use_cache=True
            )
            logits_off, _, _ = model(full_seq, start_pos=0, kv_caches=None, use_cache=False)

        last_on = logits_on[:, -1, :].float()
        last_off = logits_off[:, -1, :].float()

        diff = (last_on - last_off).abs().max().item()
        step_diffs.append(diff)
        if diff > max_diff:
            max_diff = diff

        # Sample greedy token
        tok_on = torch.argmax(last_on, dim=-1, keepdim=True)
        tok_off = torch.argmax(last_off, dim=-1, keepdim=True)

        tokens_on.append(tok_on.item())
        tokens_off.append(tok_off.item())

        # Advance state
        curr_input = tok_on
        full_seq = torch.cat([full_seq, tok_on], dim=1)

    tokens_match = (tokens_on == tokens_off)
    return max_diff, step_diffs, tokens_match
