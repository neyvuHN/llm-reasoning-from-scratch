# LLM Reasoning From Scratch

A complete, educational, and production-grade implementation of a Decoder-Only Transformer (LLaMA/Mistral style architecture) trained from scratch, featuring a custom Byte-Level BPE Tokenizer, Curriculum Pre-training on TinyStories, and Supervised Fine-Tuning (SFT) for step-by-step mathematical reasoning on GSM8K.

---

## 🏗️ Architecture & Features

- **Model Architecture:** Decoder-Only Transformer (~13.8M parameters)
  - RoPE (Rotary Position Embeddings)
  - SwiGLU Activation Function
  - RMSNorm (Pre-normalization)
  - KV-Caching for efficient autoregressive generation
  - Weight Tying (`lm_head.weight == tok_embeddings.weight`)
- **Tokenizer:** Custom Byte-Level BPE (vocab size: 8,192) trained on TinyStories + GSM8K.
- **Pre-training Pipeline:**
  - Packed Sequences with `<eos>` delimiters (0% padding waste).
  - Memory-Mapped `uint16` binary caching (`artifacts/pretrain_cache/`).
  - PyTorch Mixed Precision (AMP FP16) achieving ~56,000 tokens/s on NVIDIA T4.
  - Cosine Learning Rate Schedule with Warmup and bounded decay.
  - CheckpointManager with crash recovery and lightweight weights-only export (~52 MB).

---

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/neyvuHN/llm-reasoning-from-scratch.git
   cd llm-reasoning-from-scratch
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📊 Monitoring with TensorBoard

### 1. Xem Offline trên máy tính cá nhân (Local PC)
Sau khi tải thư mục logs từ Kaggle/Cloud về máy (ví dụ: `logs/pretrain_M0_200k/`):

1. **Cài đặt TensorBoard** (nếu chưa cài):
   ```powershell
   pip install tensorboard
   ```

2. **Khởi chạy TensorBoard thông qua module Python** (khắc phục triệt để lỗi `"The term 'tensorboard' is not recognized"` trên Windows PowerShell):
   ```powershell
   python -m tensorboard.main --logdir logs/pretrain_M0_200k --port 6006
   ```

   ```powershell
   python -m tensorboard.main --logdir "llm-reasoning-from-scratch/logs" --port 6006
   ```

3. Mở trình duyệt và truy cập:
   👉 **[http://localhost:6006](http://localhost:6006)** để xem đồ thị trực quan:
   - `Train/Loss`: Đường cong giảm loss hội tụ qua từng step.
   - `Train/LearningRate`: Chu kỳ Warmup và Cosine Decay.
   - `Train/TokensPerSecond`: Tốc độ xử lý tokens/giây của phần cứng.
   - `Val/Loss` & `Val/Perplexity`: Điểm đánh giá định kỳ trên tập validation.

---

### 2. Xem Real-time khi chạy Save Version trên Kaggle
Khi huấn luyện ở chế độ nền (Save Version / Commit) trên Kaggle:
- Code tại `notebooks/02_transformer_pretrain.ipynb` sẽ tự động khởi tạo **Localtunnel** và in ra đường link công khai + mã bảo vệ (Tunnel Password / Public IP) ngay trong tab **Logs**:
  ```text
  =================================================================
  🔗 TENSORBOARD LIVE URL: https://xxxx.loca.lt
  🔑 MẬT KHẨU (TUNNEL PASSWORD): xx.xx.xx.xx
  =================================================================
  ```
- Click vào đường link `.loca.lt`, dán mã mật khẩu IP vào ô `Tunnel Password` $\rightarrow$ Submit để theo dõi tiến độ thời gian thực.

---

## 🧪 Testing

Chạy toàn bộ 19 unit test kiểm tra kiến trúc Transformer, KV-cache, causal masking, và checkpointing:
```powershell
$env:PYTHONPATH="."
python -m unittest discover -s tests -v
```

---

## 📁 Project Structure

```text
llm-reasoning-from-scratch/
├── configs/               # Cấu hình kiến trúc mô hình và huấn luyện (YAML)
├── src/
│   ├── model/             # Transformer, Attention, RoPE, RMSNorm, SwiGLU
│   ├── tokenizer/         # Byte-Level BPE Tokenizer
│   ├── data/              # Packed Dataset, BinaryPretrainDataset (memmap)
│   └── training/          # CheckpointManager, Pretrain Engine
├── notebooks/
│   ├── 01_data_tokenizer.ipynb
│   └── 02_transformer_pretrain.ipynb
├── tests/                 # Unit tests xác thực toàn bộ pipeline
├── logs/                  # Nhật ký huấn luyện và sự kiện TensorBoard
└── artifacts/             # Tokenizer đã train, cache dữ liệu nhị phân
```
