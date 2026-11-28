# Báo Cáo Nghiên Cứu Định Lượng: Autoregressive Inference & KV Cache Profiling (Milestone 2)

> **Đề tài:** Xây dựng, Tối ưu và Căn chỉnh Mô hình Ngôn ngữ Lớn từ số 0 (Hướng C — Reasoning & Test-Time Compute)
> **Môi trường thực thi:** cuda | OS: Linux-6.18.55+-x86_64-with-glibc2.39 | PyTorch: 2.11.0+cu130
> **GPU Phần cứng:** Tesla T4 (14.56 GB VRAM)
> **Checkpoint sử dụng:** `/kaggle/input/datasets/stellatr/llm-reasoning-m0-math-checkpoints/checkpoints/pretrain/best_m0_math.pt` (Chế độ: Đánh giá chính thức M0)

---

## 1. Phương Pháp Luận Thực Nghiệm (Benchmark Protocol)

- **Kiến trúc mô hình:** Llama-style Decoder-Only Transformer (13,767,552 tham số, Non-embedding: 10,621,824, `d_model=384`, `n_layers=6`, `n_heads=6`, `head_dim=64`, `max_seq_len=2304`).
- **Độ dài ngữ cảnh kiểm thử (Context Lengths):** `{128, 512, 2048, 1024}` tokens.
- **Độ dài chuỗi sinh mới (Output Length):** 64 tokens.
- **Kỹ thuật kiểm soát:** Warm-up trước khi đo, `torch.cuda.synchronize()` ở mọi mốc thời gian, luân phiên lượt chạy ON/OFF giữa 5 lượt repeat để giảm thiểu tối đa độ trôi nhiệt độ/xung nhịp, reset peak memory stats giữa mỗi lượt chạy.

## 2. Bảng Số Liệu Định Lượng So Sánh (Quantitative Results)

| Context | Cache Mode | Throughput (tok/s) ↑ | Decode Throughput (tok/s) ↑ | TPOT / Latency (ms) ↓ | TTFT (ms) ↓ | Peak VRAM (MB) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 128 | **ON** | 192.4 ± 1.5 | 193.1 ± 1.6 | 5.18 ± 0.04 | 6.32 ± 0.08 | 105.0 MB |
| 128 | **OFF** | 160.8 ± 5.2 | 160.9 ± 5.2 | 6.22 ± 0.20 | 6.56 ± 0.39 | 110.4 MB |
| 512 | **ON** | 189.8 ± 4.8 | 191.0 ± 5.1 | 5.24 ± 0.14 | 7.36 ± 0.50 | 130.5 MB |
| 512 | **OFF** | 123.6 ± 0.9 | 123.4 ± 0.8 | 8.10 ± 0.05 | 7.23 ± 0.39 | 149.2 MB |
| 1024 | **ON** | 185.3 ± 1.9 | 191.9 ± 1.4 | 5.21 ± 0.04 | 16.97 ± 1.73 | 167.7 MB |
| 1024 | **OFF** | 51.2 ± 0.2 | 51.0 ± 0.2 | 19.59 ± 0.07 | 16.24 ± 1.70 | 227.1 MB |
| 2048 | **ON** | 169.6 ± 1.8 | 192.0 ± 0.5 | 5.21 ± 0.01 | 49.11 ± 3.78 | 337.2 MB |
| 2048 | **OFF** | 17.3 ± 0.2 | 17.3 ± 0.2 | 57.87 ± 0.72 | 47.85 ± 3.01 | 449.8 MB |

## 3. Phân Tích & Kết Luận Kỹ Thuật Dựa Trên Số Liệu Thực Đo

1. **Độ Phức Tạp Thuật Toán & Cơ Chế Tăng Tốc của KV Cache:**
   - Ở chế độ **Cache OFF**, mỗi bước giải mã mô hình phải tính toán lại toàn bộ ma trận Attention từ đầu trên toàn bộ chuỗi ngữ cảnh. Chi phí tính toán attention cho bước decode thứ $t$ là $O((T_0 + t)^2)$, dẫn đến tổng chi phí decode lũy tiến theo bậc ba $O(N T_0^2 + N^2 T_0 + N^3/3)$. Do đó, thời gian sinh mỗi token (TPOT) tăng liên tục theo chiều dài ngữ cảnh.
   - Ở chế độ **Cache ON**, các tensor Key và Value của các bước trước được giữ lại trong bộ nhớ. Mỗi bước chỉ cần thực hiện phép chiếu Q, K, V cho **1 token mới** (chi phí chiếu $O(1)$ theo ngữ cảnh) và tính attention dot-product giữa vector Query mới với $T$ vị trí Key/Value đã lưu (chi phí attention $O(T)$). Nhờ vậy, chi phí decode mỗi bước giảm từ $O(T^2)$ xuống $O(T)$, triệt tiêu toàn bộ tính toán dư thừa và giữ TPOT gần như tuyến tính/phẳng.
   - **Kết quả đo thực tế:** KV Cache đạt tốc độ giải mã nhanh hơn tới **11.11x** so với Cache OFF tại context 2048 tokens.
2. **Đánh Đổi Bộ Nhớ (Memory-Compute Tradeoff):**
   - Công thức dung lượng lý thuyết của KV Cache cho cả Key và Value:
     $$M_{KV} = 2 \times \text{batch\_size} \times n_{\text{layers}} \times n_{\text{heads}} \times \text{seq\_len} \times \text{head\_dim} \times \text{sizeof(dtype)}$$
     *(Hệ số 2 phản ánh việc lưu trữ đồng thời hai tensor Key và Value cho mỗi layer)*.
   - Dựa trên môi trường thực thi hiện tại (cuda), peak memory cao nhất ghi nhận được trong toàn bộ các lượt đo là **449.8 MB**.
   - Mức tiêu thụ VRAM này hoàn toàn nằm trong giới hạn cho phép của Tesla T4 (14.56 GB VRAM), phù hợp cho việc triển khai suy luận trên GPU đơn lẻ.
3. **Tính Đúng Đắn Về Mặt Số Học (Numerical Equivalence Gate):**
   - Sai số logits giữa Cache ON và OFF đo trực tiếp qua 16 bước decode: `max_diff = 1.48e-05` (ngưỡng dung sai cho phép < 1e-4: **[PASSED] ĐẠT CHUẨN**).
   - Chuỗi token sinh bởi Greedy Decoding: **[PASSED] TRÙNG KHỚP 100%** giữa hai chế độ.
