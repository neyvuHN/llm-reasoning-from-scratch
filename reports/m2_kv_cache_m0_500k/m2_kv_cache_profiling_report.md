# Báo Cáo Nghiên Cứu Định Lượng: Autoregressive Inference & KV Cache Profiling (Milestone 2)

> **Đề tài:** Xây dựng, Tối ưu và Căn chỉnh Mô hình Ngôn ngữ Lớn từ số 0 (Hướng C — Reasoning & Test-Time Compute)
> **Môi trường thực thi:** cuda | OS: Linux-6.18.55+-x86_64-with-glibc2.39 | PyTorch: 2.11.0+cu130
> **GPU Phần cứng:** Tesla T4 (14.56 GB VRAM)
> **Checkpoint sử dụng:** `/kaggle/input/datasets/stellatr/llm-reasoning-m0-checkpoints/llm-reasoning-from-scratch/checkpoints/pretrain/best_m0_500k.pt` (Chế độ: Đánh giá chính thức M0)

---

## 1. Phương Pháp Luận Thực Nghiệm (Benchmark Protocol)

- **Kiến trúc mô hình:** Llama-style Decoder-Only Transformer (13,767,552 tham số, Non-embedding: 10,621,824, `d_model=384`, `n_layers=6`, `n_heads=6`, `head_dim=64`, `max_seq_len=2304`).
- **Độ dài ngữ cảnh kiểm thử (Context Lengths):** `{128, 512, 2048, 1024}` tokens.
- **Độ dài chuỗi sinh mới (Output Length):** 64 tokens.
- **Kỹ thuật kiểm soát:** Warm-up trước khi đo, `torch.cuda.synchronize()` ở mọi mốc thời gian, luân phiên lượt chạy ON/OFF giữa 5 lượt repeat để giảm thiểu tối đa độ trôi nhiệt độ/xung nhịp, reset peak memory stats giữa mỗi lượt chạy.

## 2. Bảng Số Liệu Định Lượng So Sánh (Quantitative Results)

| Context | Cache Mode | Throughput (tok/s) ↑ | Decode Throughput (tok/s) ↑ | TPOT / Latency (ms) ↓ | TTFT (ms) ↓ | Peak VRAM (MB) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 128 | **ON** | 179.3 ± 4.3 | 179.8 ± 4.4 | 5.56 ± 0.14 | 6.59 ± 0.20 | 105.0 MB |
| 128 | **OFF** | 151.5 ± 4.6 | 151.8 ± 4.4 | 6.59 ± 0.20 | 7.39 ± 0.92 | 110.4 MB |
| 512 | **ON** | 182.5 ± 3.0 | 183.5 ± 3.3 | 5.45 ± 0.10 | 7.34 ± 0.46 | 130.5 MB |
| 512 | **OFF** | 122.5 ± 0.5 | 122.2 ± 0.5 | 8.18 ± 0.03 | 7.27 ± 0.35 | 149.2 MB |
| 1024 | **ON** | 177.1 ± 3.8 | 182.9 ± 4.3 | 5.47 ± 0.13 | 16.89 ± 1.65 | 167.7 MB |
| 1024 | **OFF** | 50.9 ± 0.2 | 50.7 ± 0.2 | 19.71 ± 0.07 | 16.27 ± 1.63 | 227.1 MB |
| 2048 | **ON** | 164.2 ± 4.4 | 185.3 ± 4.6 | 5.40 ± 0.14 | 49.84 ± 3.60 | 337.2 MB |
| 2048 | **OFF** | 17.0 ± 0.2 | 17.0 ± 0.2 | 58.85 ± 0.73 | 48.51 ± 3.70 | 449.8 MB |

## 3. Phân Tích & Kết Luận Kỹ Thuật Dựa Trên Số Liệu Thực Đo

1. **Độ Phức Tạp Thuật Toán & Cơ Chế Tăng Tốc của KV Cache:**
   - Ở chế độ **Cache OFF**, mỗi bước giải mã mô hình phải tính toán lại toàn bộ ma trận Attention từ đầu trên toàn bộ chuỗi ngữ cảnh. Chi phí tính toán attention cho bước decode thứ $t$ là $O((T_0 + t)^2)$, dẫn đến tổng chi phí decode lũy tiến theo bậc ba $O(N T_0^2 + N^2 T_0 + N^3/3)$. Do đó, thời gian sinh mỗi token (TPOT) tăng liên tục theo chiều dài ngữ cảnh.
   - Ở chế độ **Cache ON**, các tensor Key và Value của các bước trước được giữ lại trong bộ nhớ. Mỗi bước chỉ cần thực hiện phép chiếu Q, K, V cho **1 token mới** (chi phí chiếu $O(1)$ theo ngữ cảnh) và tính attention dot-product giữa vector Query mới với $T$ vị trí Key/Value đã lưu (chi phí attention $O(T)$). Nhờ vậy, chi phí decode mỗi bước giảm từ $O(T^2)$ xuống $O(T)$, triệt tiêu toàn bộ tính toán dư thừa và giữ TPOT gần như tuyến tính/phẳng.
   - **Kết quả đo thực tế:** KV Cache đạt tốc độ giải mã nhanh hơn tới **10.90x** so với Cache OFF tại context 2048 tokens.
2. **Đánh Đổi Bộ Nhớ (Memory-Compute Tradeoff):**
   - Công thức dung lượng lý thuyết của KV Cache cho cả Key và Value:
     $$M_{KV} = 2 \times \text{batch\_size} \times n_{\text{layers}} \times n_{\text{heads}} \times \text{seq\_len} \times \text{head\_dim} \times \text{sizeof(dtype)}$$
     *(Hệ số 2 phản ánh việc lưu trữ đồng thời hai tensor Key và Value cho mỗi layer)*.
   - Dựa trên môi trường thực thi hiện tại (cuda), peak memory cao nhất ghi nhận được trong toàn bộ các lượt đo là **449.8 MB**.
   - Mức tiêu thụ VRAM này hoàn toàn nằm trong giới hạn cho phép của Tesla T4 (14.56 GB VRAM), phù hợp cho việc triển khai suy luận trên GPU đơn lẻ.
3. **Tính Đúng Đắn Về Mặt Số Học (Numerical Equivalence Gate):**
   - Sai số logits giữa Cache ON và OFF đo trực tiếp qua 16 bước decode: `max_diff = 1.53e-05` (ngưỡng dung sai cho phép < 1e-4: **[PASSED] ĐẠT CHUẨN**).
   - Chuỗi token sinh bởi Greedy Decoding: **[PASSED] TRÙNG KHỚP 100%** giữa hai chế độ.

---

## 4. Đánh Giá Chi Tiết Từng Biểu Đồ Thực Nghiệm (Detailed Figure Analysis)

Dưới đây là phần phân tích định lượng chuyên sâu cho từng biểu đồ được tạo từ dữ liệu benchmark thực tế trên GPU Tesla T4 (thư mục lưu trữ: [reports/figures/](file:///d:/02_Coding_Workspaces/Python%20-%20VScode/CapstoneProject/llm-reasoning-from-scratch/reports/figures/)):

### 4.1. Biểu đồ 1: Throughput So Sánh (End-to-End vs. Decode Throughput)
*File ảnh:* [kv_cache_throughput.png](file:///d:/02_Coding_Workspaces/Python%20-%20VScode/CapstoneProject/llm-reasoning-from-scratch/reports/figures/kv_cache_throughput.png)

![Throughput Comparison](figures/kv_cache_throughput.png)

- **Số liệu quan sát:**
  - **Cache ON (Decode):** Duy trì gần như không đổi trên toàn bộ các dải ngữ cảnh: $179.8 \pm 4.4$ tok/s (128) $\rightarrow$ $183.5 \pm 3.3$ tok/s (512) $\rightarrow$ $182.9 \pm 4.3$ tok/s (1024) $\rightarrow$ **$185.3 \pm 4.6$ tok/s** (2048).
  - **Cache ON (End-to-End):** Đạt $179.3$ tok/s (128) và giảm nhẹ còn $164.2$ tok/s (2048) do chi phí prefill phase ban đầu tăng lên.
  - **Cache OFF:** Suy giảm mạnh theo dạng hàm hyperbol: $151.8$ tok/s (128) $\rightarrow$ $122.2$ tok/s (512) $\rightarrow$ $50.7$ tok/s (1024) $\rightarrow$ **$17.0$ tok/s** (2048), sụt giảm tới **88.8%** thông lượng.
- **Phân tích cơ chế kỹ thuật:**
  - Đường thông lượng Decode của Cache ON biểu hiện tính chất **bất biến theo độ dài ngữ cảnh** (context-invariant). Ở mỗi bước sinh token mới, mô hình chỉ thực hiện phép chiếu QKV cho đúng 1 token và tính tích vô hướng attention với các Key đã lưu trong bộ nhớ.
  - Ngược lại, Cache OFF buộc phải thực thi toàn bộ chu kỳ forward pass lặp đi lặp lại từ đầu qua cả 6 Transformer layers cho toàn bộ chuỗi $T$ tokens. Khi $T$ chạm mốc 2048, GPU phải tính $2048 \times 2048$ causal attention ở mỗi bước decode, dẫn tới thông lượng rơi tự do.

---

### 4.2. Biểu đồ 2: Next-Token Latency (Time Per Output Token - TPOT)
*File ảnh:* [kv_cache_tpot.png](file:///d:/02_Coding_Workspaces/Python%20-%20VScode/CapstoneProject/llm-reasoning-from-scratch/reports/figures/kv_cache_tpot.png)

![TPOT Latency](figures/kv_cache_tpot.png)

- **Số liệu quan sát:**
  - **Cache ON:** Đường TPOT phẳng tuyệt đối (horizontal flatline): $5.56 \pm 0.14$ ms (128) $\rightarrow$ $5.45 \pm 0.10$ ms (512) $\rightarrow$ $5.47 \pm 0.13$ ms (1024) $\rightarrow$ **$5.40 \pm 0.14$ ms** (2048).
  - **Cache OFF:** Độ trễ tăng vọt tuyến tính/phi tuyến: $6.59 \pm 0.20$ ms (128) $\rightarrow$ $8.18 \pm 0.03$ ms (512) $\rightarrow$ $19.71 \pm 0.07$ ms (1024) $\rightarrow$ **$58.85 \pm 0.73$ ms** (2048).
- **Phân tích cơ chế kỹ thuật:**
  - Với mô hình M0 (~13.8M tham số, $d_{\text{model}}=384$) chạy ở batch size 1, quá trình decode nằm hoàn toàn trong vùng **Memory-Bandwidth Bound** của GPU Tesla T4 (300 GB/s bandwidth). Ở chế độ Cache ON, lượng dữ liệu đọc ghi của mỗi bước forward chỉ là $1 \times d_{\text{model}}$ cộng thêm việc đọc KV cache tensor ($3.36 \text{ MB} - 37.11 \text{ MB}$). Vì dung lượng này nhỏ hơn nhiều so với băng thông cực đại của GPU, thời gian xử lý 1 token luôn cố định ở ngưỡng ~5.4 ms.
  - Ở chế độ Cache OFF, GPU phải đọc lại toàn bộ activations và tính toán causal attention $O(T^2)$. Độ trễ ở context 2048 chạm mức $58.85$ ms/token — tức người dùng phải chờ lâu gấp gần **11 lần** cho mỗi ký tự/token mới xuất hiện.

---

### 4.3. Biểu đồ 3: Time To First Token (TTFT)
*File ảnh:* [kv_cache_ttft.png](file:///d:/02_Coding_Workspaces/Python%20-%20VScode/CapstoneProject/llm-reasoning-from-scratch/reports/figures/kv_cache_ttft.png)

![TTFT Latency](figures/kv_cache_ttft.png)

- **Số liệu quan sát:**
  - Context 128: ON $6.59 \pm 0.20$ ms vs OFF $7.39 \pm 0.92$ ms.
  - Context 512: ON $7.34 \pm 0.46$ ms vs OFF $7.27 \pm 0.35$ ms.
  - Context 1024: ON $16.89 \pm 1.65$ ms vs OFF $16.27 \pm 1.63$ ms.
  - Context 2048: ON $49.84 \pm 3.60$ ms vs OFF $48.51 \pm 3.70$ ms.
- **Phân tích cơ chế kỹ thuật:**
  - Hai đường biểu diễn ON và OFF **gần như trùng khít nhau hoàn toàn** ở tất cả các mốc ngữ cảnh. Mức chênh lệch $< 1.3$ ms nằm hoàn toàn trong khoảng sai số chuẩn thực nghiệm của GPU timing.
  - **Ý nghĩa kiểm chứng kiến trúc:** TTFT đại diện cho Prefill Phase (xử lý prompt ban đầu trước khi sinh token đầu tiên). Ở bước này, dù bật hay tắt KV Cache, mô hình đều phải forward toàn bộ prompt $T$ tokens một lần để khởi tạo trạng thái và tính toán ma trận Attention $T \times T$. Sự tương đồng tuyệt đối giữa hai đường này chứng minh:
    1. Benchmark đo lường chính xác và tách biệt hoàn toàn giữa Prefill Phase và Decode Phase.
    2. KV Cache không gây ra overhead đáng kể nào trong giai đoạn khởi tạo ban đầu.

---

### 4.4. Biểu đồ 4: Tiêu Thụ VRAM & Hiện Tượng Đảo Ngược Bộ Nhớ (VRAM Inversion Paradox)
*File ảnh:* [kv_cache_vram.png](file:///d:/02_Coding_Workspaces/Python%20-%20VScode/CapstoneProject/llm-reasoning-from-scratch/reports/figures/kv_cache_vram.png)

![VRAM Footprint](figures/kv_cache_vram.png)

- **Số liệu quan sát:**
  - Context 128: ON $105.0$ MB | OFF $110.4$ MB | KV Cache lý thuyết: $3.36$ MB.
  - Context 512: ON $130.5$ MB | OFF $149.2$ MB | KV Cache lý thuyết: $10.11$ MB.
  - Context 1024: ON $167.7$ MB | OFF $227.1$ MB | KV Cache lý thuyết: $19.11$ MB.
  - Context 2048: ON **$337.2$ MB** | OFF **$449.8$ MB** | KV Cache lý thuyết: **$37.11$ MB**.
- **Phân tích cơ chế kỹ thuật (Nghịch lý bộ nhớ):**
  - Về mặt trực giác, việc lưu KV Cache đòi hỏi cấp phát thêm bộ nhớ động (tăng từ $3.36$ MB lên $37.11$ MB theo lý thuyết $2 \times B \times L \times H \times T \times D_h \times \text{sizeof(fp32)}$).
  - Tuy nhiên, biểu đồ thực tế cho thấy **Peak VRAM của Cache OFF luôn lớn hơn Cache ON**, và khoảng cách ngày càng nới rộng (chênh lệch $112.6$ MB tại context 2048).
  - **Nguyên nhân sâu xa (Activation Memory vs State Memory):**
    - Ở chế độ Cache OFF, tại bước decode thứ 64, mô hình phải forward một tensor có kích thước $T = 2048 + 64 = 2112$ tokens. PyTorch phải cấp phát bộ nhớ trung gian (activations) khổng lồ cho ma trận attention $2112 \times 2112$ cùng các intermediate linear projection buffers ở cả 6 layer.
    - Ở chế độ Cache ON, mỗi bước decode chỉ forward đúng $1$ token. Tensor activation cực nhỏ ($1 \times 384$). Dù tốn thêm $37.11$ MB cho tensor trạng thái KV, tổng lượng bộ nhớ đỉnh điểm (Peak Memory) của Cache ON vẫn thấp hơn nhiều so với activation đỉnh điểm của Cache OFF.

---

### 4.5. Biểu đồ 5: Hệ Số Tăng Tốc (Decode & End-to-End Speedup Factor)
*File ảnh:* [kv_cache_speedup.png](file:///d:/02_Coding_Workspaces/Python%20-%20VScode/CapstoneProject/llm-reasoning-from-scratch/reports/figures/kv_cache_speedup.png)

![Speedup Factor](figures/kv_cache_speedup.png)

- **Số liệu quan sát:**
  - **Decode Speedup:** $1.18\times$ (128) $\rightarrow$ $1.50\times$ (512) $\rightarrow$ $3.61\times$ (1024) $\rightarrow$ **$10.90\times$** (2048).
  - **End-to-End Speedup:** $1.18\times$ (128) $\rightarrow$ $1.49\times$ (512) $\rightarrow$ $3.48\times$ (1024) $\rightarrow$ **$9.63\times$** (2048).
- **Phân tích cơ chế kỹ thuật:**
  - Đồ thị tăng tốc thể hiện rõ dạng đường cong dốc đứng phi tuyến (super-linear growth) khi độ dài ngữ cảnh vượt qua ngưỡng 512 tokens.
  - Ở ngữ cảnh ngắn ($T \le 128$), chi phí overhead quản lý bộ nhớ và kernel launch của KV Cache tương đối tương đương với việc forward lại một chuỗi ngắn, mức tăng tốc chỉ đạt $1.18\times$.
  - Khi ngữ cảnh mở rộng đến 2048 tokens, KV Cache triệt tiêu hoàn toàn $O(T^2)$ tính toán thừa của 64 bước sinh, đem lại mức tăng tốc **$10.90\times$ cho Decode Phase** và **$9.63\times$ cho toàn bộ quá trình E2E**.
  - Sự chênh lệch nhỏ giữa Decode Speedup ($10.90\times$) và E2E Speedup ($9.63\times$) tại context 2048 giải thích bởi Định luật Amdahl: TTFT (Prefill Phase) chiếm ~50 ms không được tăng tốc bởi cache, do đó ghìm nhẹ tốc độ tăng tổng thể nhưng vẫn duy trì ở mức xuất sắc xấp xỉ 10x.

---

## 5. Kết Luận Chung & Định Hướng Giai Đoạn Kế Tiếp (Milestone 3)

1. **Hiệu năng vượt trội:** Inference Engine tích hợp KV Cache hoạt động chính xác tuyệt đối (sai số logits $1.53 \times 10^{-5} < 10^{-4}$), tăng tốc độ giải mã gấp **10.9 lần** và tiết kiệm hơn **112 MB Peak VRAM** ở context 2048 tokens.
2. **Sẵn sàng cho Test-Time Compute (Reasoning):** Trong các giai đoạn tiếp theo (Chain-of-Thought SFT và Reasoning Search), mô hình sẽ sinh ra các chuỗi suy luận dài hàng nghìn tokens (`<think> ... </think>`). Nếu không có KV Cache, tốc độ giải mã sẽ sụp đổ xuống mức không thể chấp nhận được (~17 tok/s). Với KV Cache, tốc độ duy trì ổn định ở mức **~185 tok/s**, tạo nền tảng vững chắc cho việc triển khai suy luận phức tạp.
3. **Chuyển giao giai đoạn:** Milestone 2 (KV Cache Profiling) chính thức nghiệm thu thành công. Mã nguồn và cấu hình inference engine sẵn sàng chuyển tiếp sang **Milestone 3: Answer-Only Supervised Fine-Tuning (M1)** trên tập dữ liệu toán học GSM8K.
