# ĐỀ CƯƠNG KỸ THUẬT (MILESTONE 1 — SYSTEM PROPOSAL)
**Đề tài:** Xây dựng, Tối ưu và Căn chỉnh Mô hình Ngôn ngữ Lớn Từ Số 0 — **Hướng C: Năng lực Suy luận & Tính toán Thời điểm Kiểm thử**  
**Sinh viên thực hiện:** Trương Thị Ngọc Huyền | **Giảng viên hướng dẫn:** Huỳnh Phước Nguyên  

---

## 1. Mục tiêu & Phạm vi Kỹ thuật
Đồ án thiết kế, lập trình và huấn luyện hoàn chỉnh một Mô hình Ngôn ngữ Lớn giải mã (Decoder-Only Transformer) hoàn toàn từ số 0 bằng **PyTorch thuần (`torch.nn.Module`)** (không sử dụng wrapper đóng gói sẵn như `AutoModelForCausalLM`), tập trung vào **Hướng C (Reasoning & Test-Time Compute)** trên tập toán học **GSM8K**.

## 2. Lựa chọn Kiến trúc & Siêu tham số Định hướng
Để khảo sát tác động của quy mô tham số (*Chinchilla Scaling*) trên phần cứng GPU đơn/đôi NVIDIA Tesla T4 (14.56 GB VRAM), hệ thống định nghĩa hai cấu hình chuẩn:

| Siêu tham số | Mô hình Cơ sở (`13.77M`) | Mô hình Mở rộng (`91.25M`) |
| :--- | :---: | :---: |
| **Tổng tham số** | `13,767,552` (~13.77M) | `91,245,312` (~91.25M) |
| **Từ vựng (`vocab_size`)** | `8,192` (Byte-Level BPE tự code) | `8,192` (Byte-Level BPE tự code) |
| **Chiều ẩn (`d_model`)** | `384` | `768` |
| **Số tầng (`n_layers`)** | `6` | `12` |
| **Số đầu chú ý (`n_heads`)** | `6` (`head_dim = 64`) | `12` (`head_dim = 64`) |
| **FFN (`intermediate_size`)** | `1,024` (SwiGLU) | `2,048` (SwiGLU) |
| **Ngữ cảnh tối đa (`max_seq_len`)** | `2,304` (RoPE $\theta = 10,000$) | `2,304` (RoPE $\theta = 10,000$) |
| **Chuẩn hóa & Weight Tying** | RMSNorm ($\epsilon = 10^{-5}$), Có | RMSNorm ($\epsilon = 10^{-6}$), Có |

## 3. Sơ đồ Kiến trúc Module Dự kiến

```text
Input Tokens ──▶ [Byte-Level BPE (8,192)]
                       │
                       ▼
                 [Token Embeddings] (Weight-Tied với LM Head)
                       │
                       ▼  × N_layers
           ┌───────────────────────────────┐
           │ RMSNorm → Causal Attention    │◄── Dynamic KV Cache [B, H, T, D]
           │           + RoPE              │
           │ Residual Add                  │
           │ RMSNorm → SwiGLU FFN          │
           │ Residual Add                  │
           └───────────────────────────────┘
                       │
                       ▼
           [Final RMSNorm → Linear LM Head]
                       │
                       ▼
       Test-Time Scaling (Greedy / Majority Voting / Best-of-N Verifier)
```

## 4. Lộ trình 4 Giai đoạn & Tiêu chí Nghiệm thu
1. **Milestone 1 (Tuần 1 — Đề cương & Tokenizer):** Hoàn thiện Byte-Level BPE từ 256 byte cơ sở, bảo toàn thẻ `<think>`, `</think>`, `<answer>`, `</answer>`, và pipeline tách dữ liệu chống rò rỉ GSM8K Test (1,319 câu).
2. **Milestone 2 (Tuần 2 — Core Transformer & KV Cache):** Nghiệm thu forward pass PyTorch thuần, sai số logits Cache ON vs OFF $< 10^{-4}$, và đo đạc profiling trên $L \in \{128, 512, 1024, 2048\}$.
3. **Milestone 3 (Tuần 3 — Pre-training & CoT SFT):** Tiền huấn luyện hỗn hợp TinyStories + Orca-Math (163.84M tokens cho 91.25M) và tinh chỉnh CoT SFT với *Response-only Loss Masking* (`label = -100`).
4. **Milestone 4 (Tuần 4 — Test-Time Scaling, Báo cáo & Demo):** Đánh giá định lượng trên 1,319 câu GSM8K Test, phân tích 5 lỗi điển hình, hoàn thiện báo cáo IEEE 6–8 trang, Web Gradio 5 Tabs và CLI offline.
