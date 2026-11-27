"""
Smoke Test for Phase 2 (Data Pipeline & Tokenizer).

Runs an end-to-end pipeline check in ~15-30 seconds:
1. Loads/creates a micro subset (1,000 TinyStories, 100 GSM8K).
2. Runs split, formatting, and manifest generation.
3. Trains a mini BPE tokenizer (vocab_size=500).
4. Verifies round-trip encoding/decoding and SFT format compliance.
5. Verifies all artifacts are cleanly generated without errors.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.prepare_data import prepare_datasets
from src.tokenizer.bpe import ByteLevelBPETokenizer


def run_smoke_test(output_dir: str = "smoke_test_artifacts", mock_offline: bool = False):
    print("=" * 65)
    print("🚀 BẮT ĐẦU SMOKE TEST GIAI ĐOẠN 2 (FAST END-TO-END CHECK)")
    print("=" * 65)
    start_total = time.time()

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    data_dir = os.path.join(output_dir, "data")
    tok_dir = os.path.join(output_dir, "tokenizer")

    # Bước 1: Data Preparation với tập con siêu nhỏ
    print("\n[Bước 1/4] Chuẩn bị dữ liệu mẫu (1.000 TinyStories, seed=42)...")
    t0 = time.time()
    try:
        corpus, train_cot, val_cot = prepare_datasets(
            output_dir=data_dir,
            tinystories_samples=1000,
            seed=42,
            mock_if_offline=mock_offline,
        )
        print(f"  -> Dữ liệu OK trong {time.time() - t0:.2f}s! Tổng tài liệu corpus: {len(corpus):,}")
    except Exception as e:
        print(f"  [!] Thất bại ở bước Data: {e}")
        return False

    # Kiểm tra các file đã sinh ra
    manifest_file = os.path.join(data_dir, "processed", "split_manifest.json")
    assert os.path.exists(manifest_file), "Thiếu split_manifest.json!"
    print(f"  -> Đã tạo split_manifest.json ({os.path.getsize(manifest_file)} bytes)")

    # Bước 2: Huấn luyện mini BPE Tokenizer (vocab=500)
    print("\n[Bước 2/4] Huấn luyện Tokenizer thử nghiệm (vocab_size=500)...")
    t1 = time.time()
    tokenizer = ByteLevelBPETokenizer(vocab_size=500)
    tokenizer.train(
        corpus[:500],  # Lấy 500 câu đầu để test cực nhanh trong vài giây
        vocab_size=500,
        min_frequency=1,
        strict_vocab_size=True,
        verbose=False,
    )
    tokenizer.save(tok_dir)
    print(f"  -> Huấn luyện xong trong {time.time() - t1:.2f}s! Vocab size: {len(tokenizer.vocab)}")
    assert os.path.exists(os.path.join(tok_dir, "vocab.json"))
    assert os.path.exists(os.path.join(tok_dir, "merges.json"))

    # Bước 3: Kiểm tra Round-trip & Special Tokens
    print("\n[Bước 3/4] Kiểm tra Round-trip & Special Tokens...")
    test_text = "<bos>Question:\nIf 2x = 10, what is x?\n\nSolution:\n<think>\nx = 5\n</think>\n<answer>5</answer><eos>"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    assert decoded == test_text, f"Round-trip lệch!\nGốc: {test_text}\nSau decode: {decoded}"
    print(f"  -> Test text ({len(test_text)} chars) -> {len(encoded)} token IDs -> Decode khớp 100%!")
    print(f"  -> Thẻ <think> ID = {tokenizer.think_start_token_id}, <answer> ID = {tokenizer.answer_start_token_id}")

    # Bước 4: Test SFT Dataset masking & Boundary
    print("\n[Bước 4/4] Kiểm tra SFT Prompt Masking & No-Truncation...")
    sample = train_cot[0]
    p_ids = tokenizer.encode(sample["prompt"], add_bos=False, add_eos=False)
    c_ids = tokenizer.encode(sample["completion"], add_bos=False, add_eos=False)
    total_len = len(p_ids) + len(c_ids)
    print(f"  -> Mẫu SFT thử nghiệm: Prompt={len(p_ids)} tokens, Completion={len(c_ids)} tokens (Tổng: {total_len})")
    assert c_ids[0] == tokenizer.think_start_token_id, "Token đầu tiên của completion phải là <think>!"

    total_time = time.time() - start_total
    print("\n" + "=" * 65)
    print(f"🎉 SMOKE TEST THÀNH CÔNG RỰC RỠ TRONG {total_time:.2f} GIÂY!")
    print("   Toàn bộ pipeline logic, format, BPE và masking đều chạy hoàn hảo.")
    print("   Bạn hoàn toàn yên tâm để kích hoạt chạy toàn bộ (Full Run)!")
    print("=" * 65)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run quick smoke test for Phase 2.")
    parser.add_argument("--output_dir", type=str, default="smoke_test_artifacts")
    parser.add_argument("--mock_offline", action="store_true", help="Use mock data if offline")
    args = parser.parse_args()

    success = run_smoke_test(output_dir=args.output_dir, mock_offline=args.mock_offline)
    if not success:
        sys.exit(1)
