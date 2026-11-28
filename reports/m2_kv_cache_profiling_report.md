# Báo Cáo Nghiên Cứu Định Lượng: Autoregressive Inference & KV Cache Profiling (Milestone 2)

> **Đề tài:** Xây dựng, Tối ưu và Căn chỉnh Mô hình Ngôn ngữ Lớn từ số 0 (Hướng C — Reasoning & Test-Time Compute)
> **Môi trường thực thi:** cpu | OS: Windows-11-10.0.26300-SP0 | PyTorch: 2.15.0+cpu
> **Checkpoint sử dụng:** `None (Random Init / Architecture Profiling)` (Chế độ: Kiểm thử kiến trúc / DEBUG)

---

## 1. Phương Pháp Luận Thực Nghiệm (Benchmark Protocol)

- **Kiến trúc mô hình:** Llama-style Decoder-Only Transformer (13,767,552 tham số, Non-embedding: 10,621,824, `d_model=384`, `n_layers=6`, `n_heads=6`, `head_dim=64`, `max_seq_len=2304`).
- **Độ dài ngữ cảnh kiểm thử (Context Lengths):** `{64, 128}` tokens.
- **Độ dài chuỗi sinh mới (Output Length):** 16 tokens.
- **Kỹ thuật kiểm soát:** Warm-up trước khi đo, `torch.cuda.synchronize()` ở mọi mốc thời gian, luân phiên lượt chạy ON/OFF giữa 2 lượt repeat để giảm thiểu tối đa độ trôi nhiệt độ/xung nhịp, reset peak memory stats giữa mỗi lượt chạy.

## 2. Bảng Số Liệu Định Lượng So Sánh (Quantitative Results)

| Context | Cache Mode | Throughput (tok/s) ↑ | Decode Throughput (tok/s) ↑ | TPOT / Latency (ms) ↓ | TTFT (ms) ↓ | Peak VRAM (MB) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 64 | **ON** | 110.1 ± 5.7 | 120.5 ± 6.6 | 8.32 ± 0.46 | 20.78 ± 0.68 | 0.0 MB |
| 64 | **OFF** | 41.8 ± 0.6 | 41.8 ± 0.6 | 23.92 ± 0.33 | 23.63 ± 0.24 | 0.0 MB |
| 128 | **ON** | 77.4 ± 5.1 | 89.3 ± 6.7 | 11.26 ± 0.84 | 38.57 ± 0.93 | 0.0 MB |
| 128 | **OFF** | 25.7 ± 0.3 | 25.6 ± 0.3 | 39.01 ± 0.42 | 36.75 ± 0.05 | 0.0 MB |

## 3. Phân Tích & Kết Luận Kỹ Thuật Dựa Trên Số Liệu Thực Đo

1. **Độ Phức Tạp Thuật Toán & Cơ Chế Tăng Tốc của KV Cache:**
   - Ở chế độ **Cache OFF**, mỗi bước giải mã mô hình phải tính toán lại toàn bộ ma trận Attention từ đầu trên toàn bộ chuỗi ngữ cảnh. Chi phí tính toán attention cho bước decode thứ $t$ là $O((T_0 + t)^2)$, dẫn đến tổng chi phí decode lũy tiến theo bậc ba $O(N T_0^2 + N^2 T_0 + N^3/3)$. Do đó, thời gian sinh mỗi token (TPOT) tăng liên tục theo chiều dài ngữ cảnh.
   - Ở chế độ **Cache ON**, các tensor Key và Value của các bước trước được giữ lại trong bộ nhớ. Mỗi bước chỉ cần thực hiện phép chiếu Q, K, V cho **1 token mới** (chi phí chiếu $O(1)$ theo ngữ cảnh) và tính attention dot-product giữa vector Query mới với $T$ vị trí Key/Value đã lưu (chi phí attention $O(T)$). Nhờ vậy, chi phí decode mỗi bước giảm từ $O(T^2)$ xuống $O(T)$, triệt tiêu toàn bộ tính toán dư thừa và giữ TPOT gần như tuyến tính/phẳng.
   - **Kết quả đo thực tế:** KV Cache đạt tốc độ giải mã nhanh hơn tới **3.46x** so với Cache OFF tại context 128 tokens.
2. **Đánh Đổi Bộ Nhớ (Memory-Compute Tradeoff):**
   - Công thức dung lượng lý thuyết của KV Cache cho cả Key và Value:
     $$M_{KV} = 2 \times \text{batch\_size} \times n_{\text{layers}} \times n_{\text{heads}} \times \text{seq\_len} \times \text{head\_dim} \times \text{sizeof(dtype)}$$
     *(Hệ số 2 phản ánh việc lưu trữ đồng thời hai tensor Key và Value cho mỗi layer)*.
   - Dựa trên môi trường thực thi hiện tại (cpu), peak memory cao nhất ghi nhận được trong toàn bộ các lượt đo là **0.0 MB**.
3. **Tính Đúng Đắn Về Mặt Số Học (Numerical Equivalence Gate):**
   - Sai số logits giữa Cache ON và OFF đo trực tiếp qua 16 bước decode: `max_diff = 1.07e-06` (ngưỡng dung sai cho phép < 1e-4: **[PASSED] ĐẠT CHUẨN**).
   - Chuỗi token sinh bởi Greedy Decoding: **[PASSED] TRÙNG KHỚP 100%** giữa hai chế độ.
