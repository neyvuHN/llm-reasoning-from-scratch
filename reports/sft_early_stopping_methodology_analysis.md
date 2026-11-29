# Báo Cáo Chuyên Sâu: Cơ Chế Early Stopping Trong Huấn Luyện SFT (Phase 5)

> **Tài liệu tham chiếu nghiên cứu khoa học — Đồ án Tốt nghiệp Hướng C (Reasoning & Test-Time Compute)**  
> **Chủ đề:** Phân tích, so sánh và chuẩn hóa cơ chế Early Stopping theo Step (Quick Validation) vs Early Stopping theo Epoch (Full Validation)  
> **Tác giả:** Phân tích phản biện kỹ thuật & Chuẩn hóa thực nghiệm Antigravity

---

## Tóm Tắt Quyết Định Thiết Kế (Executive Summary)

Ban đầu, hệ thống thiết lập **Early Stopping theo số lần Quick Validation**, tức là đánh giá sau mỗi 100 optimizer steps trên tập con 50 mẫu. Sau khi rà soát và phản biện kỹ thuật, quy trình đã được chuẩn hóa chuyển sang **Early Stopping theo epoch**, dựa trên đánh giá đầy đủ toàn bộ 500 mẫu validation ở cuối mỗi epoch.

---

## 1. So Sánh Hai Phương Pháp

| Tiêu chí | Cơ chế Ban Đầu (Step-based) | Phương Án Hiện Tại (Epoch-based) |
| :--- | :---: | :---: |
| **Thời điểm kiểm tra** | Mỗi 100 steps | Cuối mỗi epoch (~218 steps) |
| **Số mẫu validation** | 50 mẫu | 500 mẫu |
| **Patience Threshold** | 4 lần đánh giá liên tiếp | 4 epochs liên tiếp |
| **Số steps không cải thiện trước khi dừng** | Khoảng 400 steps | Khoảng 872 steps |
| **Độ ổn định của Accuracy** | Thấp hơn (phương sai cao) | Cao hơn (ổn định) |
| **Khả năng dừng quá sớm (False Early Stop)** | Cao hơn | Thấp hơn |
| **Dữ liệu dùng chọn Best Checkpoint** | 500 mẫu (Full Val) | 500 mẫu (Full Val) |
| **Tính nhất quán với Best Checkpoint** | **Không** | **Có (100% nhất quán)** |

---

## 2. Lý Do Thứ Nhất: 50 Mẫu Có Độ Nhiễu Thống Kê Rất Cao

Với thước đo Exact Match (EM) Accuracy:

$$Accuracy = \frac{N_{\text{correct}}}{N_{\text{total}}} \times 100\%$$

- **Quick Validation (50 mẫu):** Mỗi câu trả lời đúng làm thay đổi accuracy tới **2.0%**.
- **Full Validation (500 mẫu):** Mỗi câu trả lời đúng chỉ thay đổi accuracy **0.2%**.

### Phân tích trực quan độ nhạy:

```
[Quick Validation - 50 mẫu]
Step:       100      200      300      400      500      600 (Dừng sớm oan!)   700 (Bứt phá)
Accuracy:   0%  -->  2%  -->  4%  -->  2%  -->  4%  -->  2%  ------------x-->    8%
(1 câu sai ngẫu nhiên làm tụt 2%, dễ kích hoạt patience = 4)

[Full Validation - 500 mẫu]
Epoch:      1        2        3        4        5        6
Accuracy:   2.2% --> 3.0% --> 2.8% --> 3.4% --> 3.8% --> 4.6%
(Đường cong hàm mục tiêu mượt mà, phản ánh đúng năng lực tổng quát hóa)
```

> **Hệ quả:** Nếu đặt `patience = 4` và chỉ xét accuracy trên tập 50 mẫu, mô hình có thể bị dừng sớm ở step 600 do gặp cụm câu hỏi khó cục bộ, trước khi kịp đạt tới mức cải thiện nhảy vọt ở step 700. Đánh giá trên tập 500 mẫu triệt tiêu hiện tượng may rủi này.

---

## 3. Lý Do Thứ Hai: Code Ban Đầu So Sánh Lệch Hai Phân Phối Dữ Liệu

Đây là **lỗi nghiêm trọng nhất** về mặt logic thực nghiệm trong phiên bản ban đầu:

```python
# CODE CŨ (LỖI LOGIC NGHIÊM TRỌNG):
if val_strict_acc > best_val_acc:    # val_strict_acc: 50 mẫu (Quick Val)
    patience_counter = 0             # best_val_acc:   500 mẫu (Full Val)
else:
    patience_counter += 1
```

### Ví dụ về hệ quả sai lệch:
| Lần đánh giá | Quick Accuracy (50 mẫu) | Best Full Accuracy (500 mẫu) | Patience Counter | Kết quả phán đoán |
| :---: | :---: | :---: | :---: | :--- |
| Step 300 | 4.0% | 10.0% | 1 | Coi là không cải thiện |
| Step 400 | 6.0% | 10.0% | 2 | Coi là không cải thiện |
| Step 500 | 8.0% | 10.0% | 3 | Coi là không cải thiện |
| Step 600 | 8.0% | 10.0% | 4 $\to$ **Dừng!** | **Ép dừng sớm khi model đang tiến bộ từ 4% lên 8%!** |

### Cách sửa chuẩn xác trong Code hiện tại:
Chuyển toàn bộ logic Early Stopping xuống sau phần Full Validation ở cuối mỗi epoch:

```python
# CODE MỚI (CHUẨN XÁC & ĐỒNG NHẤT):
is_best_epoch = (
    full_strict_acc > best_val_acc
    or (abs(full_strict_acc - best_val_acc) < 1e-6 and epoch_val_loss < best_val_loss)
)

if is_best_epoch:
    best_val_acc = full_strict_acc
    best_val_loss = epoch_val_loss
    best_checkpoint_step = global_step
    patience_counter = 0
    # Lưu best checkpoint: best_sft_*.pt
else:
    patience_counter += 1

if patience_threshold > 0 and patience_counter >= patience_threshold:
    early_stopped = True
    break
```

Cả hai biến so sánh đều đến từ cùng tập 500 mẫu validation. Khi accuracy hòa điểm, code tiếp tục xét `epoch_val_loss` để phân định chính xác.

---

## 4. Lý Do Thứ Ba: Mô Hình Nền Tảng $M_0$ Cần Thời Gian Học Nhận Thức Toán Học

Mô hình nền tảng $M_0$ được pretrain chủ yếu trên truyện thiếu nhi (TinyStories), chưa từng được học tri thức toán học một cách có hệ thống.

Trong quá trình SFT, mô hình $M_2$ (CoT) trải qua 4 giai đoạn nhận thức tuần tự:
1. **Giai đoạn 1 — Học định dạng (Format Learning):** Học cách sinh đúng thẻ `<think>...</think>` và `<answer>...</answer>`.
2. **Giai đoạn 2 — Học cấu trúc lời giải (Structural Presentation):** Học cách trình bày phép tính, ký hiệu số học và các bước chuyển tiếp logic.
3. **Giai đoạn 3 — Học quan hệ đề bài và lời giải (Semantic Alignment):** Bắt đầu hiểu mối liên kết giữa dữ kiện câu hỏi và công thức thiết lập.
4. **Giai đoạn 4 — Cải thiện độ chính xác đáp án (Accuracy Emergence):** Exact Match Accuracy bắt đầu tăng trưởng rõ rệt.

Nếu chỉ nhìn vào Accuracy trong vài trăm steps đầu tiên, ta sẽ dừng mô hình trong lúc nó đang hoàn thiện giai đoạn 1 và 2 — thời điểm mà năng lực toán học thực sự chưa kịp bộc lộ.

---

## 5. Kiến Trúc Pipeline SFT Chuẩn Hóa

Toàn bộ quy trình huấn luyện SFT (tối đa 10 epochs) được vận hành theo cơ chế phân tầng (Dual-tier Validation) chuẩn mực:

```
                         SFT TRAINING (Max 10 Epochs)
                                      │
         ┌────────────────────────────┴────────────────────────────┐
         ▼                                                         ▼
[Quick Validation (50 mẫu)]                               [Full Validation (500 mẫu)]
- Tần suất: Mỗi 100 steps                                 - Tần suất: Cuối mỗi epoch
- Mục tiêu: Theo dõi Accuracy & Format                    - Mục tiêu: Lưu Best Checkpoint
- Ghi log: TensorBoard & CSV metrics                      - Điều khiển: Patience Counter & Early Stopping
- Quyết định: KHÔNG can thiệp dừng sớm                    - Quyết định: TIẾP TỤC hay DỪNG HUẤN LUYỆN
```

### Cấu hình tham số chuẩn (`configs/sft.yaml`):
```yaml
sft:
  epochs: 10
  early_stopping_patience: 4    # Dừng sau 4 epoch liên tiếp không cải thiện
  eval_steps: 100               # Quick eval mỗi 100 steps
  quick_eval_samples: 50        # Tập con theo dõi nhanh
  full_eval_samples: 500        # Tập kiểm định đầy đủ
```

---

## 6. Có Phải Early Stopping Theo Epoch Luôn Luôn Tốt Hơn?

**Không.** Cần phân biệt rõ ngữ cảnh thực nghiệm:
- **Với LLM siêu lớn (Llama, DeepSeek, Qwen):** Dataset có hàng triệu/hàng tỷ mẫu. Một epoch có thể kéo dài nhiều ngày hoặc nhiều tuần. Trong trường hợp đó, bắt buộc phải dùng **Early Stopping theo steps**, nhưng với điều kiện tập validation phải đủ lớn ($\ge 1,000$ mẫu) và giữ nguyên thang đo cố định.
- **Với Đồ án Capstone hiện tại:**
  - Tập huấn luyện GSM8K chỉ có $6,973$ mẫu.
  - Một epoch chỉ tương đương khoảng $218$ optimizer steps (~1.5 phút trên GPU T4).
  - Mô hình được pretrain từ truyện và mục tiêu là bộc lộ khả năng suy luận toán học.

Do đó, **Early Stopping theo epoch với Full Validation 500 mẫu và `patience = 4` là lựa chọn hoàn toàn tối ưu và hợp lý nhất về mặt phương pháp luận khoa học.** Cơ chế này đã được chứng minh hiệu quả qua thực nghiệm thực tế trên Kaggle (M1 dừng chuẩn xác ở Epoch 6 sau khi đạt đỉnh ở Epoch 2).
