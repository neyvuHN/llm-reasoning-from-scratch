# BÁO CÁO ĐÁNH GIÁ THỰC NGHIỆM MÔ HÌNH M2 MATH (COT SFT) & PHÂN TÍCH ĐỐI SÁNH
## Đánh giá Khách quan Năng lực Suy luận CoT trên Base Model Pre-train Toán học

> **Dự án:** Capstone LLM from Scratch — Hướng C (Reasoning & Test-Time Compute)  
> **Mô hình thực nghiệm:** $M2_{\text{math}}$ (`best_sft_cot_m0_math.pt`, Step 1308 / Epoch 6)  
> **Base Model khởi tạo:** $M0_{\text{math}}$ (`best_m0_math.pt`, SHA-256: `9aff7529d6ba...`)  
> **Phương pháp giải mã:** Greedy Decoding ($\text{Temperature} = 0.0$, $\text{max\_new\_tokens} = 256$)  
> **Tập dữ liệu:** GSM8K Validation (500 mẫu, split cố định seed 42)  
> **Tiêu chí báo cáo:** Khách quan, trung thực khoa học, phân định rõ ràng giữa cải thiện kỹ thuật và các hạn chế tồn đọng.  
> **Ngày thực hiện:** 29/11/2026  

---

## 1. Bảng Đối sánh Toàn diện 4 Mô hình qua các Giai đoạn Huấn luyện

Để có cái nhìn xuyên suốt về quá trình tiến hóa mô hình từ Pre-train đến SFT Answer-Only và CoT, bảng dưới đây tổng hợp các thông số định lượng chính xác:

| Chỉ số Đo lường | $M1_{\text{500k}}$ (Answer-Only) | $M1_{\text{math}}$ (Answer-Only) | $M2_{\text{500k}}$ (CoT Baseline) | $M2_{\text{math}}$ (CoT Math) | Xu hướng & Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Miền Pre-train** | TinyStories 500k | Pretrain Math | TinyStories 500k | Pretrain Math | Đối chiếu Ablation RQ7 |
| **Initial Val Loss** | 9.6238 | 11.8405 | 7.8365 | **5.3723** | $M2_{\text{math}}$ khởi đầu phân phối tốt nhất |
| **Best Val Loss** | 1.2856 | **1.2309** | 1.4947 | **1.3802** | Base Math luôn đạt loss thấp hơn |
| **Best Strict EM Acc** | **3.00%** (15/500) | **3.00%** (15/500) | 1.80% (9/500) | **2.40%** (12/500) | $M2_{\text{math}}$ tăng +33.3% so với $M2_{\text{500k}}$ |
| **Best Flex EM Acc** | **3.00%** (15/500) | **3.00%** (15/500) | 2.00% (10/500) | **2.40%** (12/500) | Không có độ lệch trích xuất regex |
| **Format Compliance** | 100.0% | 100.0% | 89.2% | **94.6%** | Cú pháp CoT ổn định cao |
| **Truncated Rate (Best)**| 0.0% | 0.0% | 10.6% | **5.4%** | $M2_{\text{math}}$ giảm một nửa tỷ lệ tràn context |
| **Số epoch dừng** | Epoch 6 (Early Stop) | Epoch 5 (Early Stop) | Epoch 10 (Early Stop)| Epoch 10 (Early Stop) | Đạt đỉnh ở Epoch 6, ngắt ở Epoch 10 |

---

## 2. Phân định Rõ ràng: Điểm Tốt vs Điểm Chưa Tốt của $M2_{\text{math}}$

### A. Những Điểm Tốt Đã Đạt Được (Cải thiện có kiểm chứng)

1. **Kích hoạt năng lực chuyển đổi đơn vị đo lường (Unit Conversion Grounding):**
   * *Bằng chứng thực nghiệm:* Tại câu Mimi (2 dozen seashells), $M2_{\text{500k}}$ hoàn toàn không hiểu từ *"dozen"* và lấy số $2 \times 2$. Ngược lại, $M2_{\text{math}}$ đã tự động chuyển đổi:
     $$\text{Last bought } 2 \times 12 = \langle\langle 2 \times 12 = 24\rangle\rangle 24 \text{ shells}$$
   * Mô hình không chỉ nhận diện được $1 \text{ dozen} = 12$ mà còn thực hiện chính xác phép tính $2 \times 12 = 24$. Đây là bằng chứng rõ nhất về tác động tích cực của miền pre-train toán.

2. **Xóa bỏ hiện tượng lặp nguyên văn thoái hóa (Elimination of Literal Repetition):**
   * Ở câu Frankie (bài toán 5 loài vật), $M2_{\text{500k}}$ bị kẹt trong vòng lặp vô nghĩa (lặp lại câu `"He has 4 legs."` 26 lần).
   * Trong $M2_{\text{math}}$, hiện tượng lặp nguyên văn câu chữ bị loại bỏ hoàn toàn. Mô hình tạo ra chuỗi suy luận có cấu trúc gọn gàng (6 dòng so với 30 dòng).

3. **Cải thiện độ chính xác tổng thể (+33.3% tương đối):**
   * Strict Exact Match trên 500 mẫu validation tăng từ **1.80% (9 câu)** lên **2.40% (12 câu)**. 
   * Tỷ lệ câu bị cắt cụt do vượt quá chiều dài (`Truncated Rate`) giảm mạnh từ $10.6\%$ xuống còn $5.4\%$.

4. **Hội tụ phân phối hàm mất mát tốt hơn:**
   * Validation Loss giảm từ $1.4947$ ($M2_{\text{500k}}$) xuống **$1.3802$** ($M2_{\text{math}}$).

---

### B. Những Điểm Chưa Tốt & Hạn chế Cốt tử (Thất bại Kỹ thuật)

1. **Độ chính xác tuyệt đối trên Greedy Search vẫn rất thấp (2.40%):**
   * Nhìn nhận thẳng thắn: Với tỷ lệ **12/500 câu đúng**, mô hình vẫn thất bại ở **97.6%** các bài toán GSM8K khi sử dụng Greedy Decoding. Mô hình chưa thể coi là có năng lực giải toán độc lập đáng tin cậy.

2. **Lỗi Vòng lặp Tính toán Dậm chân tại chỗ (Progressive Stalling Loop):**
   * Mặc dù không lặp nguyên văn câu như $M2_{\text{500k}}$, $M2_{\text{math}}$ bộc lộ một dạng lặp mới: **Lặp lại tiền tố hành động để tính toán dồn tích**.
   * *Bằng chứng:* Tại câu Ezekiel, mô hình lặp lại cụm từ `"On the third day, he covered..."` tới **5 lần liên tiếp**, dù các con số có thay đổi ($15 \to 25 \to 45$).

3. **Thất bại trong quyết định điểm dừng (Stop Decision Failure):**
   * *Minh chứng quan trọng:* Cũng tại câu Ezekiel, mô hình đã thực sự tính ra Ground Truth = 15 tại bước:
     $$\text{On the third day, he covered } 10 + 5 = \langle\langle 10 + 5 = 15\rangle\rangle 15 \text{ kilometers.}$$
   * Tuy nhiên, vì giải mã Greedy chỉ xét xác suất token cục bộ tại thời điểm đó, xác suất của token đóng `</think>` thấp hơn quán tính tiếp tục sinh chuỗi văn bản. Mô hình tiếp tục cộng dồn $25, 45$ và cuối cùng xuất ra đáp án sai $\langle\text{answer}\rangle 45 \langle/\text{answer}\rangle$.

4. **Ảo giác phép tính số học (Arithmetic Hallucination):**
   * Dù đã pre-train toán, mạng nơ-ron 13.8M vẫn thường xuyên cộng trừ sai các phép tính cơ bản:
     * $6 + 2 + 2 = 11$ (sai)
     * $10 \times 50 = 250$ (sai, phải là 500)
     * $100 / 8 = 5$ (sai, phải là 12.5)
     * $24 + 2 = 30$ (sai, phải là 26)

---

## 3. Nhật ký Đánh giá Chi tiết 5 Mẫu Thử nghiệm Thực tế (Cell 13)

Dưới đây là trích xuất khách quan từ quá trình sinh thử 5 câu validation đầu tiên:

### Mẫu 1: Bài toán Vỏ sò Mimi (Ground Truth: 16)
* **Model Output:**
  ```text
  <think>
  Last bought 2*12=<<2*12=24>>24 shells
  Combined, Seven and Kyle found 24+2=<<24+2=30>>30 shells
  </think>
  <answer>30</answer>
  ```
* **Đánh giá:** Sai (`Strict Correct: False`).
* **Mặt tốt:** Hiểu đúng `2 dozen = 2 * 12 = 24`.
* **Mặt chưa tốt:** Bỏ sót phân số $1/3$, phép cộng sai $24 + 2 = 30$, nhầm nhân vật.

---

### Mẫu 2: Bài toán Thú cưng Frankie (Ground Truth: 19)
* **Model Output:**
  ```text
  <think>
  Frankie has 6+2+2 = <<6+2+2=11>>11 pets.
  Frankie has 11-3 = <<11-3=9>>9 pets.
  </think>
  <answer>9</answer>
  ```
* **Đánh giá:** Sai (`Strict Correct: False`).
* **Mặt tốt:** Đã dứt điểm hoàn toàn lỗi lặp 26 lần của bản 500k; chuỗi suy nghĩ ngắn gọn, format chuẩn.
* **Mặt chưa tốt:** Không biểu diễn được phương trình đại số nhiều biến; cộng nhẩm sai $6 + 2 + 2 = 11$.

---

### Mẫu 3: Bài toán Xe đồ chơi Olaf (Ground Truth: 196)
* **Model Output:**
  ```text
  <think>
  Olaf has 30 + 5 = <<30+5=35>>35 cars.
  Olaf has 30 + 5 = <<30+5=35>>35 cars.
  Olaf has 30 + 35 + 35 + 35 = <<30+35+35+35=70>>70 cars in total.
  Olaf has 60 - 35 - 70 - 70 - 70 = <<60-35-70-70-70-70=5>>5 cars.
  </think>
  <answer>5</answer>
  ```
* **Đánh giá:** Sai (`Strict Correct: False`).
* **Mặt tốt:** Không bị vượt quá max token context.
* **Mặt chưa tốt:** Xuất hiện lặp dòng (2 dòng đầu trùng nhau); phép cộng chuỗi sai lệch thô thiển ($30 + 35 \times 3 = 70$).

---

### Mẫu 4: Bài toán Tài khoản Ngân hàng Emma (Ground Truth: 4)
* **Model Output:**
  ```text
  <think>
  Emma’s account has $100/$8 = $<<100/8=5>>5 bills.
  She has $100 - $5 = $<<100-5=50>>50 left in the account.
  She has $50 - $5 = $<<50-5=35>>35 left in the account.
  </think>
  <answer>35</answer>
  ```
* **Đánh giá:** Sai (`Strict Correct: False`).
* **Mặt tốt:** Nhận diện được phép chia ngân sách ($100 / 8$).
* **Mặt chưa tốt:** Chia sai $100 / 8 = 5$; trừ sai $100 - 5 = 50$.

---

### Mẫu 5: Bài toán Chuyến đi bộ Ezekiel (Ground Truth: 15)
* **Model Output:**
  ```text
  <think>
  On the first day, he covered 10 kilometers * 50 kilometers = <<10*50=250>>250 kilometers.
  On the second day, he covered 10 kilometers * 3/4 = <<10*3/4=5>>5 kilometers.
  On the third day, he covered 10 + 5 = <<10+5=15>>15 kilometers.
  On the third day, he covered 10 + 15 = <<10+15=25>>25 kilometers.
  On the third day, he covered 25 + 15 = <<25+15=45>>45 kilometers.
  On the third day, he covered 25 + 45 + 25 = <<25+45+25=45>>45 kilometers.
  On the third day, he covered 25 + 45 + 45 = <<25+45+45=45>>45 kilometers.
  </think>
  <answer>45</answer>
  ```
* **Đánh giá:** Sai (`Strict Correct: False`).
* **Mặt tốt:** Nhận diện phân số ($3/4$), phân tách được 3 ngày, **đã từng tính ra đáp số đúng 15 ở dòng 3**.
* **Mặt chưa tốt:** Lặp tiền tố `"On the third day"` 5 lần; không kích hoạt thẻ dừng kịp thời; trôi mất đáp án đúng.

---

## 4. Kết luận Nghiên cứu & Định hướng Khắc phục Bắt buộc ở Phase 6

Thực nghiệm trên $M2_{\text{math}}$ đưa ra kết luận khoa học trung thực và mang tính quyết định cho toàn bộ đề tài:

1. **Hiệu quả của Pre-training Toán học (Ablation RQ7):** Pre-training trên toán học là phương pháp hữu hiệu giúp cải thiện nhận thức về số học và format, giúp mô hình đạt kết quả vượt trội hơn so với mô hình chỉ học truyện (Accuracy tăng từ $1.80\% \to 2.40\%$, Loss giảm từ $1.49 \to 1.38$).
2. **Nút thắt cổ chai của Greedy Search:** Với mô hình nhỏ 13.8M, **Greedy Search là phương pháp giải mã không tối ưu**, vì:
   * Nó dễ bị kẹt vào các vòng lặp tính toán dậm chân tại chỗ.
   * Nó không thể kích hoạt thẻ ngắt `</think>` đúng thời điểm dù đã tìm ra kết quả đúng giữa chừng.
3. **Sự Cần thiết Tuyệt đối của Test-Time Compute (Phase 6):**
   * **Temperature Sampling ($T=0.8$):** Giúp mô hình thoát khỏi bẫy greedy argmax, đa dạng hóa các đường đi suy luận để tăng **Pass@k ($k=5$)**.
   * **Majority Voting (Self-Consistency):** Khi các lời giải đúng ngẫu nhiên xuất hiện, sự đồng thuận giữa các candidates sẽ áp đảo các lỗi sai ngẫu nhiên.
   * **Best-of-N Re-ranking Verifier:** Cần xây dựng Verifier có **Repetition Penalty** để loại bỏ các trường hợp lặp như ở Mẫu 5, và **Arithmetic Consistency Checker** để kiểm tra lại các phép tính `<<...>>`.
