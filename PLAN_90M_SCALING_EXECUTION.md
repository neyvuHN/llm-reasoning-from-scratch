# KẾ HOẠCH TRIỂN KHAI MÔ HÌNH 90M — BẢN HOÀN THIỆN
> **Dự án:** LLM Reasoning from Scratch — Test-Time Compute & Scaling (Capstone Hướng C)  
> **Phiên bản:** 2.0 (Chốt phương án thực chiến All-in-One — Chạy xuyên đêm trên Kaggle)  
> **Tác giả:** Nhóm nghiên cứu & Antigravity AI Assistant  
> **Phần cứng mục tiêu:** Kaggle Notebooks (2x NVIDIA Tesla T4 16GB, PyTorch DDP / Mixed Precision FP16)

---

## I. TỔNG HỢP CÁC QUYẾT ĐỊNH ĐÃ THỐNG NHẤT (KEY DECISIONS)

Sau khi thảo luận và phản biện khoa học, kế hoạch triển khai mô hình 90M được chốt các điểm cốt tử sau:

1. **Gộp Pre-training làm 1 vòng duy nhất (Joint Pre-training with Data Mixture):**
   * Không chia nhỏ thành 2 giai đoạn tách rời để tránh:
     - Hiện tượng **Quên thảm khốc (Catastrophic Forgetting)** về ngữ pháp và cấu trúc câu tự nhiên.
     - Hiện tượng **Sốc Gradient / Sai lệch Learning Rate** khi phải reset scheduler giữa 2 phase.
   * Huấn luyện **1 chu kỳ Cosine Decay liền mạch** từ step 0 đến step cuối cùng.
2. **Nâng cấp Đậm đặc Dữ liệu Toán học (Math-Heavy Mixture):**
   * Tăng gấp hơn 2 lần lượng bài toán so với bản 13.77M trước đây:
     - **General Text (60% ~ 60M tokens):** Lấy **300.000 câu chuyện TinyStories** (`roneneldan/TinyStories`).
     - **Math Text (40% ~ 35M–40M tokens):** Lấy **80.000 – 100.000 bài toán Orca-Math** (`microsoft/orca-math-word-problems-200k`) đã qua bộ lọc khử trùng rò rỉ (Zero 13-gram test leakage).
     - **Tổng cộng:** **~95M – 100M tokens** (đảm bảo hoàn thành trọn vẹn trong ~10 tiếng trên Dual T4).
   * **Bảo vệ tính toàn vẹn khoa học:** Tuyệt đối không đưa GSM8K raw vào giai đoạn Pre-train.
3. **Cơ chế Checkpoint Bền vững qua Kaggle Dataset API (Resilience Engine):**
   * Tích hợp trực tiếp **Kaggle API Key** (`KAGGLE_USERNAME`, `KAGGLE_KEY` lưu trong Kaggle Secrets).
   * Lưu cục bộ mỗi **200 steps** (`interim_checkpoint.pt`).
   * Tự động đồng bộ và tạo phiên bản mới lên **Kaggle Dataset riêng** mỗi **1.000 steps (~35–45 phút/lần)** hoặc ngay khi đạt **Best Validation Loss**.
   * Hỗ trợ **Cross-Session Auto-Resume:** Nếu phiên 12h bị ngắt, phiên sau chỉ cần bấm chạy là tự động tải checkpoint mới nhất về và train tiếp từ step đó.
4. **Kiến trúc Context Window chuẩn xác:**
   * Giữ nguyên `max_seq_len: 2304` cho cấu trúc RoPE và Rotary Embeddings cache.
   * Sử dụng `train_seq_len: 512` trong giai đoạn Pre-training (tối ưu tốc độ xử lý batch) và mở rộng lên `1024` trong giai đoạn CoT SFT.

---

## II. THÔNG SỐ KIẾN TRÚC MÔ HÌNH 90M

```yaml
model:
  architecture: decoder_only
  vocab_size: 8192          # Byte-Level BPE đã huấn luyện từ Giai đoạn 2
  d_model: 768              # Chuẩn mực GPT-2 Small
  n_layers: 12              # 12 Transformer Blocks
  n_heads: 12               # 12 Attention Heads (head_dim = 64)
  head_dim: 64
  intermediate_size: 2048   # SwiGLU FFN (tỷ lệ 8/3 d_model xấp xỉ)
  max_seq_len: 2304         # RoPE Context Window tối đa của kiến trúc
  attention: causal_mha     # Causal Multi-Head Attention
  positional_encoding: rope # Rotary Position Embeddings
  normalization: rmsnorm    # RMSNorm (eps = 1e-6)
  feed_forward: swiglu      # SwiGLU Gated Activation
  weight_tying: true        # Chia sẻ ma trận trọng số Token Embedding & LM Head
```

* **Tổng tham số:** $\approx 89.8\text{M}$ parameters.
* **Bộ nhớ tĩnh (Static VRAM):** Weights FP16 (~180MB) + Optimizer AdamW FP32 (~720MB) $\approx 1.1\text{GB}$/GPU (hoàn toàn an toàn trên 16GB của card T4).

---

## III. LỘ TRÌNH VẬN HÀNH KHÉP KÍN (ALL-IN-ONE PIPELINE)

```mermaid
flowchart TD
    A["Bước 1: Khởi tạo & Đồng bộ Tokenizer BPE 8192<br/>(Lấy từ Dataset llm-reasoning-artifacts)"] --> B["Bước 2: Nạp & Trộn Hỗn Hợp Dữ liệu Pretrain<br/>60% TinyStories (300k) + 40% Orca-Math (100k)"]
    B --> C["Bước 3: Joint Pre-training 90M Model<br/>Ngân sách: ~95M tokens | 1 chu kỳ Cosine Decay<br/>Thời gian: ~7.5 - 8.0 giờ (T4 x 2)"]
    C --> D["Bước 4: Chain-of-Thought SFT (Mô hình M2)<br/>GSM8K Train 6.973 câu (8 epochs)<br/>Thời gian: ~1.0 - 1.2 giờ"]
    D --> E["Bước 5: Test-Time Scaling Benchmark (Phase 6)<br/>500 câu Validation | K in {1, 3, 5}<br/>Greedy vs Majority Voting vs Best-of-N"]
    E --> F["Bước 6: Xuất Báo cáo & So sánh đối chuẩn<br/>13.77M Baseline vs 90M Target Model"]
```

### Bảng phân bổ Thời gian thực tế trên Kaggle Dual GPU T4 ($\times 2$):

| Giai đoạn | Dữ liệu đầu vào | Chiều dài chuỗi | Token Budget | Thời gian ước tính (T4 $\times$ 2) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Chuẩn bị & Tokenizer** | BPE 8192 (sẵn có) | — | — | **~10 phút** |
| **2. Joint Pre-training** | 300k TinyStories + 100k Orca-Math | 512 | ~95M tokens | **~7.5 – 8.0 giờ** |
| **3. CoT SFT (Phase 5)** | GSM8K SFT-train (6.973 câu) | 512 – 1024 | ~10M tokens | **~1.0 – 1.2 giờ** |
| **4. Test-Time Scaling (Phase 6)**| GSM8K Validation (500 câu, 6 lần sinh) | Max 256 new | 3.000 lời giải | **~45 – 60 phút** |
| **5. Xuất Kết quả (Phase 7)** | Biểu đồ Scaling & Bảng CSV | — | — | **~10 phút** |
| **TỔNG CỘNG** | **Toàn bộ Pipeline trong 1 Notebook** | — | **~105M tokens** | **~9.5 – 10.5 GIỜ**<br>*(An toàn tuyệt đối dưới trần 12h!)* |

---

## IV. CƠ CHẾ CHECKPOINTING BỀN VỮNG QUA KAGGLE DATASET API

### 1. Chiến lược Lưu Checkpoint Định kỳ & Đồng bộ Cloud
* **Lớp 1 (Local Rotating Cache):** Cứ mỗi **200 steps**, ghi đè checkpoint tạm vào `/kaggle/working/checkpoints/latest_checkpoint.pt`.
* **Lớp 2 (Cloud Sync via Kaggle API):** Cứ mỗi **1.000 steps (~35–45 phút)** hoặc **khi đạt Best Val Loss**, script tự động nén và đẩy phiên bản mới lên Kaggle Dataset cá nhân (ví dụ: `llm-reasoning-90m-checkpoints`).
* **Lớp 3 (Stage-Gate Artifacts):** Chốt cố định các file trọng số nhẹ (`best_weights.pt` ~180MB):
  - `best_m0_90m_pretrain.pt` (sau khi xong Pretrain).
  - `best_sft_cot_m0_90m.pt` (sau khi xong CoT SFT).

### 2. Logic Tự Động Tiếp Tục (Cross-Session Auto-Resume)
Khi mở một session mới trên Kaggle và bấm Run:
```python
# 1. Kiểm tra xem trên Kaggle Dataset đã có checkpoint chưa
if os.path.exists('/kaggle/input/llm-reasoning-90m-checkpoints/latest_checkpoint.pt'):
    print('🔄 Phát hiện Checkpoint từ phiên trước! Đang phục hồi trạng thái...')
    ckpt = torch.load('/kaggle/input/llm-reasoning-90m-checkpoints/latest_checkpoint.pt')
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    start_step = ckpt['step']
    tokens_processed = ckpt['tokens_processed']
    print(f'✅ Phục hồi thành công! Tiếp tục huấn luyện từ Step {start_step} ({tokens_processed/1e6:.1f}M tokens)...')
```
* Nếu phiên cũ chạy được 8 tiếng và dừng ở step 3.200 $\rightarrow$ Phiên mới sẽ **chạy tiếp từ step 3.201**, không bao giờ bị mất công train lại từ đầu!

---

## V. MA TRẬN SO SÁNH NGHIỆM THU (CAPSTONE DEFENSE MATRIX)

Bảng số liệu đối chứng chính thức để đưa vào báo cáo nghiệm thu Milestone 3 & Milestone 4:

| Phương pháp Giải mã / Test-Time | Baseline 13.77M (Hiện có) | Target Model 90M (Thực nghiệm mới) | Ý nghĩa Khoa học & Đóng góp |
| :--- | :---: | :---: | :--- |
| **Greedy Search ($T=0$)** | 0.59% (Tiny) / ~2.4% (Math) | *Đo lường* | Đo lường mức cải thiện của Parameter Scaling |
| **Pass@1 (Sample $T=0.8$)** | 2.78% | *Đo lường* | Năng lực trung bình của 1 lời giải ngẫu nhiên |
| **Pass@3** | ~5.50% | *Đo lường* | Trần tiềm năng không gian tìm kiếm ở $K=3$ |
| **Pass@5** | 8.33% | *Đo lường* | Trần tiềm năng tối đa (Oracle Bound) ở $K=5$ |
| **Majority Voting ($K=5$)** | 2.78% (Bão hòa do thiếu consensus) | *Kỳ vọng tăng vọt* | Khả năng hội tụ số đông của mô hình dung lượng lớn |
| **Best-of-N Combined ($N=5$)** | 1.86% (Bị Reward Hacking) | *Kỳ vọng tăng vọt* | Hiệu quả lọc và chấm điểm của Verifier số học |

---

## VI. HƯỚNG DẪN THAO TÁC TRÊN KAGGLE TRƯỚC KHI BẤM CHẠY

1. **Chuẩn bị Kaggle API Key:**
   - Vào `kaggle.com` $\rightarrow$ Settings $\rightarrow$ Bấm **Create New Token** $\rightarrow$ Tải file `kaggle.json`.
   - Vào Notebook $\rightarrow$ Menu **Add-ons** $\rightarrow$ **Secrets** $\rightarrow$ Thêm 2 biến:
     - `KAGGLE_USERNAME`
     - `KAGGLE_KEY`
2. **Cấu hình Notebook:**
   - **Accelerator:** Chọn **GPU T4 x 2**.
   - **Internet:** Bật **Internet on**.
3. **Thêm Datasets vào Input:**
   - Dataset `llm-reasoning-artifacts` (hoặc `llm-reasoning-m0-200k-checkpoints` chứa tokenizer).
4. **Bấm chạy:**
   - Chọn **Save Version** $\rightarrow$ **Save & Run All (Commit)** $\rightarrow$ Đi ngủ và sáng mai nhận trọn vẹn thành quả!
