# LLM Reasoning From Scratch

[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![100% From Scratch](https://img.shields.io/badge/Architecture-100%25%20From%20Scratch-blue.svg)](#)
[![Kaggle Dual T4 Verified](https://img.shields.io/badge/Hardware-Kaggle%20Dual%20T4%20Verified-20BEFF.svg?logo=kaggle)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Xây dựng, tối ưu và căn chỉnh Mô hình Ngôn ngữ Lớn (SLM **13.77M** và **91.25M** tham số) hoàn toàn từ số 0 bằng **PyTorch thuần (`torch.nn.Module`)**, theo **Hướng C: Năng lực Suy luận & Tính toán Thời điểm Kiểm thử (Reasoning & Test-Time Compute)** trên tập chuẩn **GSM8K**.

---

## 🧭 Sơ đồ Kiến trúc & Pipeline (End-to-End)

```mermaid
flowchart LR
    A["1. Byte-Level BPE<br/>(Vocab 8,192)"] --> B["2. Decoder-Only Transformer<br/>(RoPE, RMSNorm, SwiGLU)"]
    B --> C["3. Dynamic KV Cache<br/>(O(T²) → O(T) Decode)"]
    C --> D["4. Joint Pre-training<br/>(TinyStories + Orca-Math<br/>163.84M tokens, Anti-Leak)"]
    D --> E["5. CoT SFT<br/>(&lt;think&gt;...&lt;/think&gt;&lt;answer&gt;<br/>Response-only Loss Mask)"]
    E --> F["6. Test-Time Compute<br/>(Greedy, Majority Voting,<br/>Best-of-N Verifier)"]
```

---

## 🏆 Kết quả Nổi bật (Verified Benchmarks)

| Hạng mục | 13.77M (`M2_Math`) | 91.25M (`M2_90M`) | Ghi chú |
| :--- | :---: | :---: | :--- |
| **KV Cache Speedup ($L=2048$, T4)** | **10.90×** (`185.3 tok/s`) | **29.81×** (`99.9 tok/s`) | TPOT phẳng: `5.40 ms` / `10.01 ms` |
| **Pre-train Val Loss / PPL** | `1.9450` / `7.00` | **`1.3381` / `3.81`** | `163.84M tokens` (5,000 steps) |
| **SFT CoT Val Loss** | `1.3693` | **`1.0114`** | Format Compliance `88.10%` (Test) |
| **GSM8K Test Greedy ($T=0.0$)** | `0.76%` | **`2.65%`** (+250.0% rel.) | Toàn bộ 1,319 câu Test |
| **GSM8K Test Best-of-N ($N=5, T=0.4$)** | `1.74%` | **`4.17%`** (+139.7% rel.) | Verifier 3 thành phần (AST + Format + Consensus) |
| **GSM8K Test Pass@5 ($T=0.4$)** | `4.09%` | **`10.69%`** (+161.4% rel.) | Cận trên lý tưởng (Oracle) |

---

## 📄 Quy chuẩn Trình bày Báo cáo (IEEE Paper Format)

Báo cáo khoa học của dự án được trình bày theo **chuẩn định dạng IEEE** (bố cục 2 cột). Theo quy chuẩn của IEEE, toàn bộ hình ảnh (`Figures`) và bảng biểu (`Tables`) đều được căn đặt ở **đầu hoặc cuối cột/trang**, thay vì chèn trực tiếp vào giữa khối văn bản:

> *"Place any figures, tables, and equations at the top or bottom of a column, rather than in the middle."*  
> — Nguồn: **[Scribbr — IEEE Paper Format](https://www.scribbr.com/ieee/ieee-paper-format/)**

* **Template IEEE tham chiếu (đã lưu trong repo):** [`reports/IEEE-paper-format-template.docx`](reports/IEEE-paper-format-template.docx)

---

## ⚡ Tái lập Kết quả Một Chạm (One-Click Reproduction)

### 1. Cài đặt môi trường
```bash
git clone https://github.com/neyvuHN/llm-reasoning-from-scratch.git
cd llm-reasoning-from-scratch
pip install -r requirements.txt
```

### 2. One-Click Run — Tái lập Toàn bộ chỉ với 1 Lệnh (~1–2 phút)
Giám khảo không cần chạy lại toàn bộ 1,319 câu (~4.8 giờ GPU). Chỉ cần chạy **1 lệnh duy nhất** dưới đây để tự động kiểm tra toàn bộ Unit Tests, xác thực Checkpoint `91.25M` và chạy Spot-check Pipeline TTS trên tập GSM8K Test:

```powershell
# Tái lập một chạm (Unit Tests + Verify 91.25M Checkpoint + GSM8K Spot-Check)
python scripts/reproduce.py

# Hoặc chạy tái lập xong tự động mở luôn Web Demo Gradio 5 Tabs:
python scripts/reproduce.py --demo
```

Hoặc khởi chạy riêng từng thành phần Demo / Kiểm tra nhanh:

```powershell
# Khởi chạy Web Demo Tương tác Gradio (5 Tabs: Arena, Faithfulness Lab, Loss, KV Cache, TTS)
python app.py

# Hoặc Demo Offline trên Terminal CLI (dự phòng khi không mở web)
python scripts/demo_reasoning.py

# Hoặc chạy Unit Tests riêng
python -m unittest discover -s tests -v
```

### 3. Tái lập Toàn bộ Benchmark Chính thức (Full Reproduction)
Để chạy lại đầy đủ toàn bộ bảng số liệu đối chuẩn trên **1,319 câu GSM8K Test** (khuyến nghị chạy trên GPU CUDA / Kaggle T4):

```bash
# Chạy full E1-E7 benchmark (1,319 câu)
python -m src.evaluation.eval_phase7_benchmark --output_dir results/phase7_90m

# Tổng hợp bảng báo cáo & thống kê từ kết quả thô
python scripts/analyze_phase7_results.py

# Chạy lại KV Cache Profiling (L in {128, 512, 1024, 2048})
python scripts/benchmark_kv_cache.py --checkpoint checkpoints/sft_M2_checkpoints/best_m2_90m_weights.pt
```

> **Lưu ý kiểm định offline (không cần checkpoint):** Thêm cờ `--allow_mock` vào `eval_phase7_benchmark` để kiểm tra luồng trích xuất và chấm điểm mà không cần nạp trọng số thật.

---

## 📦 Danh sách Checkpoints (8 Mô hình Tiến hóa)

Toàn bộ trọng số được lưu trong `checkpoints/` (hoặc tải từ Kaggle Datasets công khai của dự án khi triển khai trên cloud):

| # | Tên Checkpoint | Đường dẫn | Kích thước | Vai trò |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `M0_500k_Base` | `checkpoints/pretrain_M0_basemodels/best_m0_500k_weights.pt` | 13.77M | Pre-train TinyStories (500k) |
| 2 | `M1_500k_AO` | `checkpoints/sft_M1_checkpoints/sft_ao_m0_500k_weights.pt` | 13.77M | SFT Answer-Only từ 500k |
| 3 | `M2_500k_CoT` | `checkpoints/sft_M2_checkpoints/sft_cot_m0_500k_best_weights.pt` | 13.77M | SFT CoT từ 500k |
| 4 | `M0_Math_Base` | `checkpoints/pretrain_M0_basemodels/best_m0_math_weights.pt` | 13.77M | Pre-train TinyStories + Orca-Math |
| 5 | `M1_Math_AO` | `checkpoints/sft_M1_checkpoints/sft_ao_m0_math_best_weights.pt` | 13.77M | SFT Answer-Only từ Math |
| 6 | `M2_Math_CoT` | `checkpoints/sft_M2_checkpoints/sft_cot_m0_math_best_weights.pt` | 13.77M | SFT CoT từ Math |
| 7 | `M0_90M_Base` | `checkpoints/pretrain_M0_basemodels/best_m0_90m_weights.pt` | 91.25M | Joint Pre-train 163.84M tokens |
| 8 | `M2_90M_CoT` | `checkpoints/sft_M2_checkpoints/best_m2_90m_weights.pt` | 91.25M | **Mô hình Suy luận Hoàn chỉnh** |

Bạn có thể kiểm tra tính toàn vẹn của bất kỳ checkpoint nào bằng:
```bash
python scripts/verify_checkpoint.py checkpoints/sft_M2_checkpoints/best_m2_90m_weights.pt
```

---

## 📊 Giám sát Huấn luyện với TensorBoard

```powershell
python -m tensorboard.main --logdir logs --port 6006
```
Truy cập **[http://localhost:6006](http://localhost:6006)** để xem `Train/Loss`, `Train/LearningRate`, `Train/TokensPerSecond`, `Val/Loss` và `Val/Perplexity`.

---

## 📁 Cấu trúc Thư mục

```text
llm-reasoning-from-scratch/
├── app.py                      # Giao diện Web Gradio 5 Tabs (Demo & Faithfulness Lab)
├── configs/                    # Cấu hình kiến trúc mô hình 13.77M & 91.25M (YAML)
├── src/
│   ├── model/                  # TransformerLM, Attention, RoPE, RMSNorm, SwiGLU, KVCache
│   ├── tokenizer/              # Byte-Level BPE Tokenizer (from scratch)
│   ├── data/                   # PackedDataset, BinaryPretrainDataset (memmap)
│   ├── inference/              # InferenceEngine, Greedy/Sampling/Majority/Best-of-N
│   ├── verifier/               # Verifier 3 thành phần & AST Arithmetic Checker
│   ├── evaluation/             # eval_phase7_benchmark.py & GSM8K evaluator
│   └── demo/                   # ModelManager (lazy loading) & ReasoningService
├── scripts/                    # demo_reasoning.py, benchmark_kv_cache.py, analyze_phase7_results.py
├── checkpoints/                # 8 checkpoints tiến hóa (Base -> AO -> CoT -> 91.25M)
├── results/                    # Dữ liệu CSV/JSON thực nghiệm (KV Cache, Phase 7, TTS)
├── reports/                    # Báo cáo định lượng, biểu đồ PNG & đề cương Milestone 1
├── notebooks/                  # Notebooks huấn luyện & đánh giá trên Kaggle Dual T4
└── tests/                      # Unit tests xác thực toàn bộ pipeline
```
