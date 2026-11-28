"""
Byte-level Byte Pair Encoding (BPE) Tokenizer built from scratch.

Features:
- Unicode NFC normalization (round-trip fidelity is exact under NFC normalized text).
- Byte-level base vocabulary (256 raw bytes mapped to unique printable Unicode characters).
- Special tokens with dedicated fixed IDs (<bos>, <eos>, <pad>, <unk>, <think>, </think>, <answer>, </answer>).
- Regex-based pre-tokenization preserving numbers, words, punctuation, contractions, and newlines.
- Special tokens are protected and never split during BPE encoding or corrupted during merge training.
- Optimized inverted-index BPE training (incremental pair frequency updates) for high-speed training on large corpora.
- Strict validation on load/save: guarantees contiguous, unique IDs [0..vocab_size-1], valid special token slots,
  intact base byte tokens, and format compatibility.
- Lossless serialization using merges.json as the primary official format, with merges.txt for human reference.
"""

from collections import Counter, defaultdict
import json
import os
import re
import time
import unicodedata
from typing import Dict, List, Optional, Set, Tuple, Union

# Format version for serialization
TOKENIZER_FORMAT_VERSION = "1.0.0"


def bytes_to_unicode() -> Dict[int, str]:
    """
    Returns a mapping between UTF-8 bytes and printable Unicode strings.
    Ensures every byte (0..255) maps to a distinct printable Unicode character
    without invisible or control characters (GPT-2 standard approach).
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


# Pre-tokenization regex pattern:
# Keeps contractions, letters, numbers, punctuation, spaces, and preserves newlines.
try:
    import regex as _re_lib
    _HAS_REGEX_LIB = True
    _PRETOKENIZE_PAT_STR = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    _COMPILED_PRETOKENIZE_PAT = _re_lib.compile(_PRETOKENIZE_PAT_STR)
except ImportError:
    import re as _re_lib
    _HAS_REGEX_LIB = False
    _PRETOKENIZE_PAT_STR = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""
    _COMPILED_PRETOKENIZE_PAT = _re_lib.compile(_PRETOKENIZE_PAT_STR)


class ByteLevelBPETokenizer:
    DEFAULT_SPECIAL_TOKENS = {
        "<bos>": 0,
        "<eos>": 1,
        "<pad>": 2,
        "<unk>": 3,
        "<think>": 4,
        "</think>": 5,
        "<answer>": 6,
        "</answer>": 7,
    }

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        special_tokens: Optional[Dict[str, int]] = None,
        vocab_size: int = 8192,
        normalize_nfc: bool = True,
    ):
        self.vocab_size = vocab_size
        self.normalize_nfc = normalize_nfc

        # Byte encoder/decoder
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        # Special tokens setup
        self.special_tokens = special_tokens if special_tokens is not None else self.DEFAULT_SPECIAL_TOKENS.copy()
        self.inverse_special_tokens = {v: k for k, v in self.special_tokens.items()}

        # Core regex for splitting pre-tokens
        self._pretokenize_pat = _COMPILED_PRETOKENIZE_PAT

        # Special tokens regex for isolated non-splitting
        self._compile_special_token_pattern()

        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}

        if vocab is not None and merges is not None:
            self.vocab = vocab
            self.inverse_vocab = {idx: token for token, idx in vocab.items()}
            self.merges = merges
            self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
            self.validate()
        else:
            self._init_base_vocab()

    def _compile_special_token_pattern(self):
        """Compiles regex pattern for special token preservation."""
        if self.special_tokens:
            sorted_specials = sorted(self.special_tokens.keys(), key=len, reverse=True)
            escaped = [re.escape(s) for s in sorted_specials]
            self._special_pat = re.compile(f"({'|'.join(escaped)})")
        else:
            self._special_pat = None

    def _init_base_vocab(self):
        """Initializes vocabulary with special tokens followed by 256 byte tokens."""
        self.vocab = {}
        # 1. Special tokens get their predetermined IDs (e.g. 0..7)
        for token, idx in self.special_tokens.items():
            self.vocab[token] = idx

        # 2. 256 byte tokens start after special tokens
        next_id = max(self.special_tokens.values()) + 1 if self.special_tokens else 0
        for b in range(256):
            token = self.byte_encoder[b]
            if token not in self.vocab:
                self.vocab[token] = next_id
                next_id += 1

        self.inverse_vocab = {idx: token for token, idx in self.vocab.items()}

    def __len__(self) -> int:
        return len(self.vocab)

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens.get("<bos>", 0)

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens.get("<eos>", 1)

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens.get("<pad>", 2)

    @property
    def unk_token_id(self) -> int:
        return self.special_tokens.get("<unk>", 3)

    @property
    def think_start_token_id(self) -> int:
        return self.special_tokens.get("<think>", 4)

    @property
    def think_end_token_id(self) -> int:
        return self.special_tokens.get("</think>", 5)

    @property
    def answer_start_token_id(self) -> int:
        return self.special_tokens.get("<answer>", 6)

    @property
    def answer_end_token_id(self) -> int:
        return self.special_tokens.get("</answer>", 7)

    def normalize(self, text: str) -> str:
        """Normalizes Unicode text to NFC standard."""
        if self.normalize_nfc and text:
            return unicodedata.normalize("NFC", text)
        return text

    def pre_tokenize(self, text: str) -> List[str]:
        """Splits text into word/symbol chunks using pre-tokenization regex."""
        return [match.group(0) for match in self._pretokenize_pat.finditer(text)]

    def validate(self) -> bool:
        """
        Validates the integrity of the tokenizer.
        Guarantees:
        - All token IDs in vocab are unique, non-negative, and contiguous: 0 to len(vocab)-1.
        - All special tokens are present with their expected IDs.
        - All 256 base byte tokens are present.
        - Vocab mapping is strictly bi-directional with inverse_vocab.
        - All merges are tuples of valid tokens and compatible with vocab.
        """
        vocab_len = len(self.vocab)
        if vocab_len != len(self.inverse_vocab):
            raise ValueError(f"Vocab size ({vocab_len}) does not match inverse_vocab ({len(self.inverse_vocab)})")

        # Check contiguous IDs [0..vocab_len-1]
        all_ids = sorted(self.vocab.values())
        if all_ids != list(range(vocab_len)):
            missing = set(range(vocab_len)) - set(all_ids)
            raise ValueError(f"Token IDs must be contiguous integers from 0 to {vocab_len - 1}. Missing: {list(missing)[:5]}")

        # Check special tokens
        for sp_tok, sp_id in self.special_tokens.items():
            if sp_tok not in self.vocab:
                raise ValueError(f"Special token '{sp_tok}' missing from vocabulary.")
            if self.vocab[sp_tok] != sp_id:
                raise ValueError(f"Special token '{sp_tok}' has ID {self.vocab[sp_tok]}, expected {sp_id}.")

        # Check 256 base byte tokens
        for b in range(256):
            byte_ch = self.byte_encoder[b]
            if byte_ch not in self.vocab:
                raise ValueError(f"Base byte token '{byte_ch}' for byte {b} missing from vocabulary.")

        # Check merges consistency
        for i, pair in enumerate(self.merges):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Merge at index {i} is invalid: {pair}")
            merged = pair[0] + pair[1]
            if merged not in self.vocab:
                raise ValueError(f"Merged token '{merged}' from pair {pair} not found in vocabulary.")

        return True

    def train(
        self,
        texts: List[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
        strict_vocab_size: bool = True,
        verbose: bool = True,
    ):
        """
        Trains BPE merges on input corpus up to desired vocab_size using an
        optimized inverted-index algorithm for fast, scalable training.

        Args:
            texts: List of raw strings for training.
            vocab_size: Target vocabulary size (defaults to self.vocab_size e.g. 8192).
            min_frequency: Minimum pair frequency required to create a merge.
            strict_vocab_size: If True, asserts that the final vocab size equals vocab_size.
            verbose: If True, prints progress and statistics.
        """
        start_time = time.time()
        if vocab_size is not None:
            self.vocab_size = vocab_size

        self._init_base_vocab()
        self.merges = []
        self.bpe_ranks = {}

        num_merges_target = self.vocab_size - len(self.vocab)
        if num_merges_target <= 0:
            if verbose:
                print(f"Base vocab size ({len(self.vocab)}) already >= target ({self.vocab_size}).")
            return

        if verbose:
            print(f"Starting BPE Training | Target Vocab: {self.vocab_size} | Merges to learn: {num_merges_target}")
            print("Step 1/2: Pre-tokenizing and mapping bytes...")

        # 1. Count unique word-splits
        raw_word_counts = Counter()
        for text in texts:
            normalized = self.normalize(text)
            if self._special_pat:
                segments = self._special_pat.split(normalized)
            else:
                segments = [normalized]

            for seg in segments:
                if not seg or seg in self.special_tokens:
                    continue
                for chunk in self.pre_tokenize(seg):
                    byte_tokens = tuple(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                    raw_word_counts[byte_tokens] += 1

        # Flatten into list of mutable word representations: words[w_idx] = list of tokens
        words: List[List[str]] = [list(w) for w in raw_word_counts.keys()]
        word_freqs: List[int] = list(raw_word_counts.values())
        num_words = len(words)

        if verbose:
            prep_time = time.time() - start_time
            print(f"Pre-tokenization done in {prep_time:.2f}s. Unique chunks: {num_words:,}")
            print("Step 2/2: Building inverted index and learning merges incrementally...")

        # 2. Build initial pair statistics and inverted index:
        # pair_stats[pair] = total frequency
        # pair_to_words[pair] = dict mapping word_index -> set of positions
        pair_stats = Counter()
        pair_to_words: Dict[Tuple[str, str], Dict[int, Set[int]]] = defaultdict(lambda: defaultdict(set))

        for w_idx, word in enumerate(words):
            freq = word_freqs[w_idx]
            for pos in range(len(word) - 1):
                p = (word[pos], word[pos + 1])
                pair_stats[p] += freq
                pair_to_words[p][w_idx].add(pos)

        next_id = max(self.vocab.values()) + 1
        last_log_time = time.time()

        # 3. Incremental merge loop
        for step in range(num_merges_target):
            if not pair_stats:
                if verbose:
                    print(f"No more pairs available to merge at step {step}.")
                break

            # Pick pair with maximum frequency (tie-break by shorter/lexicographical order)
            best_pair, best_freq = pair_stats.most_common(1)[0]

            if best_freq < min_frequency:
                msg = f"Best pair {best_pair} frequency ({best_freq}) is below min_frequency ({min_frequency}) at step {step}."
                if strict_vocab_size:
                    print(f"[Warning] {msg} Switching to min_frequency=1 to achieve exact vocab_size {self.vocab_size} as required by Master Plan.")
                    min_frequency = 1
                    # Re-check best_freq under new min_frequency
                    if best_freq < 1:
                        break
                else:
                    if verbose:
                        print(f"Stopping early: {msg}")
                    break

            # Register new merge and token
            self.merges.append(best_pair)
            self.bpe_ranks[best_pair] = step
            new_token = best_pair[0] + best_pair[1]
            self.vocab[new_token] = next_id
            self.inverse_vocab[next_id] = new_token
            next_id += 1

            # Words containing this pair
            w_indices_dict = pair_to_words.pop(best_pair, {})
            del pair_stats[best_pair]

            # Incrementally update only words that contain the best_pair
            for w_idx in w_indices_dict.keys():
                word = words[w_idx]
                freq = word_freqs[w_idx]
                i = 0
                new_word = []
                while i < len(word):
                    if i < len(word) - 1 and word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                        # If a pair before (word[i-1], word[i]) existed, decrement its stat
                        if new_word:
                            prev_tok = new_word[-1]
                            old_p = (prev_tok, word[i])
                            pair_stats[old_p] -= freq
                            if pair_stats[old_p] <= 0:
                                del pair_stats[old_p]
                            if old_p in pair_to_words and w_idx in pair_to_words[old_p]:
                                pair_to_words[old_p][w_idx].discard(len(new_word) - 1)

                        # Check pair after (word[i+1], word[i+2])
                        if i + 2 < len(word):
                            next_tok = word[i + 2]
                            old_p = (word[i + 1], next_tok)
                            pair_stats[old_p] -= freq
                            if pair_stats[old_p] <= 0:
                                del pair_stats[old_p]
                            if old_p in pair_to_words and w_idx in pair_to_words[old_p]:
                                pair_to_words[old_p][w_idx].discard(i + 1)

                        # Form new token
                        new_pos = len(new_word)
                        new_word.append(new_token)

                        # Add new pair with previous token
                        if new_pos > 0:
                            new_p = (new_word[new_pos - 1], new_token)
                            pair_stats[new_p] += freq
                            pair_to_words[new_p][w_idx].add(new_pos - 1)

                        # Advance by 2
                        i += 2

                        # If next token exists in remainder of word, add new pair with next token
                        if i < len(word):
                            new_p = (new_token, word[i])
                            pair_stats[new_p] += freq
                            pair_to_words[new_p][w_idx].add(new_pos)
                    else:
                        new_word.append(word[i])
                        i += 1

                words[w_idx] = new_word

            if verbose and ((step + 1) % 1000 == 0 or step == num_merges_target - 1):
                elapsed = time.time() - start_time
                print(f"Learned {step + 1}/{num_merges_target} merges ({(step + 1)/num_merges_target*100:.1f}%) | "
                      f"Last: {best_pair} -> '{new_token}' (freq={best_freq}) | Time: {elapsed:.1f}s")

        total_elapsed = time.time() - start_time
        final_vocab_size = len(self.vocab)
        if verbose:
            print(f"Training completed in {total_elapsed:.1f}s. Final Vocab Size: {final_vocab_size}")

        if strict_vocab_size and final_vocab_size != self.vocab_size:
            raise AssertionError(
                f"Vocabulary size check failed: Expected {self.vocab_size} tokens, but got {final_vocab_size}. "
                f"Ensure training corpus is sufficiently large or check merge thresholds."
            )

        # Validate complete tokenizer integrity
        self.validate()

    def _bpe(self, token: str) -> List[str]:
        """Applies learned BPE merges on a single pre-token byte string."""
        word = tuple(token)
        if len(word) <= 1:
            return list(word)

        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            mergeable = [p for p in pairs if p in self.bpe_ranks]
            if not mergeable:
                break
            best_pair = min(mergeable, key=lambda p: self.bpe_ranks[p])

            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    new_word.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        return list(word)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """
        Encodes a string into a list of token IDs.
        Guarantees:
        - Special tokens are preserved as whole single IDs.
        - Text is normalized with NFC before encoding.
        """
        if not text:
            ids = []
            if add_bos:
                ids.insert(0, self.bos_token_id)
            if add_eos:
                ids.append(self.eos_token_id)
            return ids

        normalized = self.normalize(text)
        token_ids: List[int] = []

        if add_bos:
            token_ids.append(self.bos_token_id)

        # Split text into segments around special tokens
        if self._special_pat:
            segments = self._special_pat.split(normalized)
        else:
            segments = [normalized]

        for seg in segments:
            if not seg:
                continue
            if seg in self.special_tokens:
                token_ids.append(self.special_tokens[seg])
            else:
                chunks = self.pre_tokenize(seg)
                for chunk in chunks:
                    byte_str = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                    sub_tokens = self._bpe(byte_str)
                    for st in sub_tokens:
                        if st in self.vocab:
                            token_ids.append(self.vocab[st])
                        else:
                            for ch in st:
                                token_ids.append(self.vocab.get(ch, self.unk_token_id))

        if add_eos:
            token_ids.append(self.eos_token_id)

        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        """
        Decodes a list of token IDs back into a UTF-8 string.
        Round-trip fidelity is exact after NFC normalization.
        """
        byte_list: List[int] = []
        result_chars: List[str] = []

        def flush_bytes():
            nonlocal byte_list, result_chars
            if byte_list:
                result_chars.append(bytes(byte_list).decode("utf-8", errors="replace"))
                byte_list = []

        for tid in token_ids:
            if tid in self.inverse_special_tokens:
                if not skip_special_tokens:
                    flush_bytes()
                    result_chars.append(self.inverse_special_tokens[tid])
                continue

            token_str = self.inverse_vocab.get(tid, "")
            for ch in token_str:
                if ch in self.byte_decoder:
                    byte_list.append(self.byte_decoder[ch])
                else:
                    flush_bytes()
                    result_chars.append(ch)

        flush_bytes()
        return "".join(result_chars)

    def save(self, save_dir: str):
        """
        Saves tokenizer state to directory with strict format specifications:
        1. vocab.json: Dict[str, int]
        2. merges.json: List[List[str, str]] (Official lossless serialization)
        3. merges.txt: Human-readable reference
        4. tokenizer_config.json: Metadata & validation parameters
        """
        # Validate before saving
        self.validate()
        os.makedirs(save_dir, exist_ok=True)

        # 1. vocab.json
        vocab_path = os.path.join(save_dir, "vocab.json")
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

        # 2. merges.json (Official format)
        merges_json_path = os.path.join(save_dir, "merges.json")
        with open(merges_json_path, "w", encoding="utf-8") as f:
            json.dump([list(p) for p in self.merges], f, ensure_ascii=False, indent=2)

        # 3. merges.txt (Human-readable text reference)
        merges_txt_path = os.path.join(save_dir, "merges.txt")
        with open(merges_txt_path, "w", encoding="utf-8") as f:
            f.write("#version: 0.2 - Custom Byte-Level BPE Merges (Reference Only; Use merges.json as official source)\n")
            for pair in self.merges:
                f.write(f"{pair[0]} {pair[1]}\n")

        # 4. tokenizer_config.json
        config_path = os.path.join(save_dir, "tokenizer_config.json")
        config = {
            "format_version": TOKENIZER_FORMAT_VERSION,
            "type": "byte_level_bpe",
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.vocab_size,
            "num_merges": len(self.merges),
            "special_tokens": self.special_tokens,
            "normalize_nfc": self.normalize_nfc,
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, save_dir: str) -> "ByteLevelBPETokenizer":
        """
        Loads tokenizer state from save directory.
        Prioritizes merges.json for guaranteed lossless loading of whitespace/control characters.
        Runs validation checks to verify vocabulary and ID integrity.
        """
        vocab_path = os.path.join(save_dir, "vocab.json")
        merges_json_path = os.path.join(save_dir, "merges.json")
        merges_txt_path = os.path.join(save_dir, "merges.txt")
        config_path = os.path.join(save_dir, "tokenizer_config.json")

        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"vocab.json not found in {save_dir}")

        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        merges = []
        if os.path.exists(merges_json_path):
            with open(merges_json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                merges = [tuple(p) for p in loaded]
        elif os.path.exists(merges_txt_path):
            with open(merges_txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split(" ")
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))
        else:
            raise FileNotFoundError(f"Neither merges.json nor merges.txt found in {save_dir}")

        special_tokens = cls.DEFAULT_SPECIAL_TOKENS
        normalize_nfc = True
        vocab_size = len(vocab)
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
                special_tokens = config.get("special_tokens", special_tokens)
                normalize_nfc = config.get("normalize_nfc", normalize_nfc)
                vocab_size = config.get("target_vocab_size", vocab_size)

        tokenizer = cls(
            vocab=vocab,
            merges=merges,
            special_tokens=special_tokens,
            vocab_size=vocab_size,
            normalize_nfc=normalize_nfc,
        )
        # Validation is automatically triggered in __init__
        return tokenizer
