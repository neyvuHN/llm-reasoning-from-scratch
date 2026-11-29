# KẾ HOẠCH TRIỂN KHAI MÔ HÌNH 90M — QUY MÔ DỮ LIỆU ĐỈNH CAO (200M+ TOKENS)
> **Dự án:** LLM Reasoning from Scratch — Test-Time Compute & Scaling (Capstone Hướng C)  
> **Phiên bản:** 3.0 (Kịch bản Mở rộng Cực đại: ~225 Triệu Tokens — 2 Phiên / 2 Accounts)  
> **Tác giả:** Nhóm nghiên cứu & Antigravity AI Assistant  
> **Phần cứng mục tiêu:** Kaggle Notebooks (2x NVIDIA Tesla T4 16GB, PyTorch DDP / Mixed Precision FP16)

---

## I. TỔNG HỢP CÁC QUYẾT ĐỊNH ĐÃ THỐNG NHẤT (KEY DECISIONS)

Sau khi phản biện khoa học và thảo luận thực tế, toàn bộ kế hoạch triển khai mô hình 90M được chốt cố định các điểm cốt tử sau:

### 1. Gộp Pre-training làm 1 vòng duy nhất (Joint Pre-training with Data Mixture)
* Không chia nhỏ thành 2 giai đoạn tách rời để tránh:
  - Hiện tượng **Quên thảm khốc (Catastrophic Forgetting)** về ngữ pháp và cấu trúc câu tự nhiên.
  - Hiện tượng **Sốc Gradient / Sai lệch Learning Rate** khi phải reset scheduler giữa 2 phase.
* Huấn luyện **1 chu kỳ Cosine Decay liền mạch** từ step 0 đến step cuối cùng.

### 2. Nâng cấp Đậm đặc Dữ liệu Toán học (Quy mô Đỉnh cao ~225M Tokens)
Nhận định: Mô hình $M0_{\text{math}}$ 13.77M trước đây đã tích lũy tới **123.72 Triệu tokens**. Do đó, đối với mô hình mục tiêu **90M tham số** (gấp 6.5 lần về dung lượng biểu diễn), dữ liệu huấn luyện chính thức được nâng lên **~225 TRIỆU TOKENS**:

| Chỉ số Quy mô | Bản cũ (13.77M) | Kế hoạch ban đầu (100M) | **BẢN CHỐT CHÍNH THỨC (200M+)** |
| :--- | :---: | :---: | :---: |
| **Số tham số mô hình** | 13.77M | 89.8M | **89.8M ($d_{\text{model}}=768$, 12 layers)** |
| **Dữ liệu General Text** | 500k stories (~106M tok) | 300k stories (~60M tok) | **700.000 stories (~145 Triệu tokens)** |
| **Dữ liệu Toán (Orca-Math)** | 40k bài (~17.2M tok) | 100k bài (~35M tok) | **180.000 bài toán (~65 Triệu tokens)**<br>*(Khai thác gần như toàn bộ 200k bài của Microsoft!)* |
| **Dữ liệu SFT CoT (GSM8K)**| 7k bài $\times 10$ ep (~15M tok)| 7k bài $\times 8$ ep (~11M tok)| **7.000 bài $\times 10$ epochs (~15 Triệu tokens)** |
| **TỔNG LƯỢNG DATA TRAIN** | **~123.72M tokens** | **~106M tokens** | **~225 TRIỆU TOKENS (Gấp đôi bản 13.77M cũ!)** |

* **Bảo vệ tính toàn vẹn khoa học:** Tuyệt đối không đưa GSM8K raw vào giai đoạn Pre-train.

### 3. Cơ chế Checkpoint Bền vững qua Kaggle Dataset API (Resilience Engine)
* Tích hợp trực tiếp **Kaggle API Key** (`KAGGLE_USERNAME`, `KAGGLE_KEY` lưu trong Kaggle Secrets).
* **Lưu cục bộ (Lớp 1):** Mỗi **200 steps** ghi đè checkpoint tạm vào `/kaggle/working/checkpoints/interim_checkpoint.pt`.
* **Đồng bộ Cloud (Lớp 2):** Tự động đóng gói và tạo phiên bản mới lên **Kaggle Dataset riêng** (`llm-reasoning-90m-checkpoints`) mỗi **1.000 steps (~35–45 phút/lần)** hoặc ngay khi đạt **Best Validation Loss**.
* **Hỗ trợ Cross-Session Auto-Resume:** Nếu phiên 12h bị ngắt, phiên sau chỉ cần bấm chạy là tự động tải checkpoint mới nhất về và train tiếp từ step đó, không bao giờ mất công train lại từ đầu.

### 4. Kiến trúc Context Window chuẩn xác
* Giữ nguyên `max_seq_len: 2304` cho cấu trúc RoPE và Rotary Embeddings cache.
* Sử dụng `train_seq_len: 512` trong giai đoạn Pre-training (tối ưu tốc độ xử lý batch) và mở rộng lên `1024` trong giai đoạn CoT SFT.

---

## II. CHIẾN LƯỢC VẬN HÀNH 2 PHIÊN (CROSS-SESSION PROTOCOL)

Vì tổng lượng dữ liệu là 225M tokens, thời gian tính toán trên Dual T4 (~3.200 – 3.500 tok/s) sẽ mất khoảng **~17 – 19 tiếng liên tục**. Giải pháp là chia làm **2 Phiên chạy nối tiếp qua 2 tài khoản Kaggle** sử dụng cơ chế lưu tự động qua **Kaggle Dataset API**:

```mermaid
sequenceDiagram
    participant AccA as Phiên 1 (Tài khoản A — Đêm nay)
    participant KDataset as Kaggle Dataset: llm-reasoning-90m-checkpoints
    participant AccB as Phiên 2 (Tài khoản B — Sáng mai)

    Note over AccA: Khởi tạo model 90M từ Scratch<br/>Bắt đầu Joint Pre-training (210M tokens)
    AccA->>KDataset: Mỗi 1.000 steps: Tự động đẩy Checkpoint mới nhất lên
    Note over AccA: Chạy hết ~11.5 tiếng (đạt ~140M - 150M tokens)
    AccA->>KDataset: Đẩy State-Gate Checkpoint (Session 1 Final)

    Note over AccB: Bạn mở máy sáng mai, đăng nhập Account B
    AccB->>KDataset: Kéo Checkpoint Session 1 Final về
    Note over AccB: Nạp Optimizer, Scaler, Global Step<br/>Train nốt ~60M tokens Pretrain còn lại (~4 tiếng)
    Note over AccB: Chạy CoT SFT 10 epochs (~1.5 tiếng)
    Note over AccB: Chạy Test-Time Scaling Phase 6 (~1 tiếng)
    Note over AccB: Xuất bảng so sánh đối chuẩn 13.77M vs 90M hoàn tất!
```

---

## III. THÔNG SỐ KIẾN TRÚC MÔ HÌNH 90M (CHUẨN GPT-2 SMALL)

```yaml
model:
  architecture: decoder_only
  vocab_size: 8192          # BPE Vocab đã chuẩn hóa
  d_model: 768              # Kích thước ẩn chuẩn
  n_layers: 12              # 12 lớp Transformer
  n_heads: 12               # 12 Attention heads (head_dim = 64)
  head_dim: 64
  intermediate_size: 2048   # SwiGLU Gated Activation
  max_seq_len: 2304         # RoPE Context Window
  attention: causal_mha     # Causal Multi-Head Attention
  positional_encoding: rope # Rotary Position Embeddings
  normalization: rmsnorm    # RMSNorm (eps = 1e-6)
  feed_forward: swiglu      # SwiGLU
  weight_tying: true        # Chia sẻ ma trận Token Embeddings & LM Head
```

* **Tổng tham số:** $\approx 89.8\text{M}$ parameters.
* **Bộ nhớ tĩnh (Static VRAM):** Weights FP16 (~180MB) + Optimizer AdamW FP32 (~720MB) $\approx 1.1\text{GB}$/GPU (hoàn toàn an toàn trên 16GB của card T4).

---

## IV. LỘ TRÌNH THỰC THI CHI TIẾT 2 GIAI ĐOẠN

### 🌙 Phiên 1: Đêm nay (Tài khoản Kaggle A — Khởi chạy Pre-train)
1. **Thiết lập:** Bật **GPU T4 $\times$ 2**, **Internet on**.
2. **Kaggle Secrets:** Nạp `KAGGLE_USERNAME` và `KAGGLE_KEY`.
3. **Mục tiêu:** Chạy Pre-training hỗn hợp 60% TinyStories + 40% Orca-Math từ step 0 đến khi hết session (khoảng 11 – 11.5 tiếng, tích lũy ~140M – 150M tokens).
4. **Cơ chế an toàn:** Script tự động cập nhật phiên bản checkpoint lên Kaggle Dataset `llm-reasoning-90m-checkpoints` mỗi **1.000 steps (~40 phút/lần)**.

### ☀️ Phiên 2: Sáng mai (Tài khoản Kaggle B — Hoàn tất Pre-train, SFT & TTS)
1. **Thiết lập:** Bật **GPU T4 $\times$ 2**, **Internet on**. Add dataset `llm-reasoning-90m-checkpoints` vào Input.
2. **Tự động phục hồi:** Script phát hiện checkpoint của Phiên 1, tự động resume chính xác từ step cuối cùng.
3. **Hoàn tất Pre-train:** Chạy nốt lượng tokens còn lại để chạm mốc **210M tokens**.
4. **Kích hoạt CoT SFT (Phase 5):** Chạy 10 epochs trên 6.973 câu GSM8K CoT.
5. **Kích hoạt Test-Time Scaling (Phase 6):** Đo lường Greedy, Pass@k, Majority Voting, Best-of-N trên 500 câu Validation.
6. **Tổng kết:** Xuất báo cáo khoa học đối chuẩn năng lực giữa 13.77M và 90M.

---

## V. MA TRẬN KẾT QUẢ KỲ VỌNG (MILESTONE 3 & 4 EVALUATION MATRIX)

Với **225M tokens**, mô hình 90M được kỳ vọng sẽ tạo ra bước nhảy vọt thực sự về năng lực suy luận:

| Chỉ số Đo lường | Baseline 13.77M (Cũ) | Mục tiêu 90M (225M tokens) | Đánh giá Giá trị Đề tài |
| :--- | :---: | :---: | :--- |
| **Greedy Exact Match ($T=0$)** | 0.59% (Tiny) / 2.40% (Math) | **~12.0% – 18.0%** | Bứt phá về năng lực giải toán độc lập |
| **Pass@1 (Sampling $T=0.8$)** | 2.78% | **~14.0% – 20.0%** | Nền tảng phân phối lời giải chất lượng cao |
| **Pass@5 (Oracle Bound)** | 8.33% | **~35.0% – 45.0%** | Không gian tìm kiếm rộng mở cho Test-Time Compute |
| **Majority Voting ($K=5$)** | 2.78% (Bão hòa do thiếu consensus)| **~22.0% – 28.0%** | Đồng thuận số đông phát huy sức mạnh tối đa |
| **Best-of-N Combined ($N=5$)** | 1.86% (Bị Reward Hacking) | **~25.0% – 32.0%** | Verifier số học lọc đúng lời giải chính xác |

---

## VI. BẢNG KIỂM TRA CHUẨN BỊ (PRE-FLIGHT CHECKLIST)

- [ ] **Kaggle API Token:** Đã có file `kaggle.json`, đã thêm `KAGGLE_USERNAME` và `KAGGLE_KEY` vào Secrets.
- [ ] **Tài khoản Kaggle A:** Đã bật **Accelerator = GPU T4 x 2**, **Internet = On**.
- [ ] **Input Dataset:** Đã add `llm-reasoning-artifacts` (chứa tokenizer `vocab.json`).
- [ ] **Khởi chạy:** Bấm **Save Version** $\rightarrow$ **Save & Run All (Commit)** trên Tài khoản A cho đêm nay!
