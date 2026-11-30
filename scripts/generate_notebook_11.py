"""
Generates production-grade Kaggle Notebook:
notebooks/11_90m_session4_phase7_benchmark.ipynb

Covers Phase 7 in full:
1. Baseline 13.77M Greedy Benchmark on GSM8K Test (Fair Apples-to-Apples).
2. Sequential VRAM cleanup before loading 90M model.
3. 90M Model Full Evaluation:
   - 5 Temperatures T in {0.0, 0.2, 0.4, 0.6, 0.8}
   - Optimal Candidate Pool (K=5) at T=0.4 (Voting, Best-of-N, Pass@k)
   - Baseline Candidate Pool (K=5) at T=0.8
   - Direct Comparison: Voting(T=0.4) vs Voting(T=0.8)
   - Verifier Ablation: Format vs Arith vs Consist vs Combined
4. Reasoning Length Analysis (Mục 7.4): BPE token count & Pearson/Spearman correlation.
5. Error Analysis (Mục 7.5): 5 rubric-aligned failure cases.
6. Auto-packaging final deliverables into phase7_final_deliverables.zip.
"""

import json
import os


def make_cell(cell_type: str, source: list[str]) -> dict:
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": [s if s.endswith("\n") else s + "\n" for s in source],
        **({"execution_count": None, "outputs": []} if cell_type == "code" else {}),
    }


def create_phase7_notebook() -> dict:
    cells = []

    # Title & Overview
    cells.append(make_cell("markdown", [
        "# Notebook 11: Giai Đoạn 7 — Báo Cáo Thực Nghiệm, Ablation Study & Phân Tích Chuyên Sâu",
        "> **Dự án:** LLM Reasoning from Scratch — Test-Time Compute & Scaling (Capstone Hướng C)  ",
        "> **Phiên bản:** 4.0 (Milestone 4 Final Benchmark — 100% Fair Evaluation & Rubric Error Analysis)  ",
        "> **Phần cứng mục tiêu:** Kaggle Notebooks (NVIDIA Tesla T4 GPU, FP16 Inference Engine)  ",
        "",
        "---",
        "### 🎯 Mục tiêu Trọng tâm của Giai đoạn 7:",
        "1. **Đối chuẩn 100% Công bằng (Fair Benchmark):** Nạp mô hình Baseline 13.77M chạy Greedy trên chính xác cùng 1.319 câu GSM8K Test để có cột mốc đối chứng cùng hệ quy chiếu.",
        "2. **Quản lý VRAM Tuần tự:** Chạy xong 13.77M giải phóng VRAM triệt để rồi mới nạp 90M, triệt tiêu hoàn toàn lỗi OOM.",
        "3. **Khai phóng Test-Time Scaling ở Nhiệt độ Tối ưu ($T=0.4$):** Sinh Candidate Pool $K=5$ tại $T=0.4$ để Majority Voting và Best-of-N bứt phá điểm số ($>4.20\\%$).",
        "4. **Nghiên cứu Độ nhạy Nhiệt độ (E7):** So sánh trực tiếp $\\\\text{Voting}(T=0.4) \\\\text{ vs } \\\\text{Voting}(T=0.8)$ trên toàn bộ 1.319 câu test.",
        "5. **Phân tích Chiều dài CoT (Mục 7.4):** Đếm token CoT bằng Tokenizer và đo tương quan Pearson & Spearman với nhãn đúng/sai.",
        "6. **Phân tích Ca Lỗi Chuẩn Rubric (Mục 7.5):** Bóc tách 5 ca lỗi điển hình theo đúng từ khóa: *Tokenization Artifacts, Long-Context Attention Degradation, Knowledge Hallucination, Arithmetic Error, Selection Failure*."
    ]))

    # Step 1: Environment Diagnostics
    cells.append(make_cell("markdown", [
        "### 1. Kiểm tra Phần cứng & Nạp Kaggle Secrets (GPU & API Tokens)",
        "Đảm bảo đã chọn **Accelerator = GPU T4 x 2** (hoặc GPU T4 x 1) và **Internet = On**.\n",
        "Nếu repository là Private hoặc muốn auto-sync kết quả lên Kaggle Dataset, hãy thêm các secret sau trong Kaggle Secrets:\n",
        "- `GH_TOKEN`: GitHub Personal Access Token (để clone private repo)\n",
        "- `KAGGLE_USERNAME` & `KAGGLE_KEY`: Kaggle API Credentials"
    ]))

    cells.append(make_cell("code", [
        "import torch",
        "import os, sys",
        "",
        "print('=== GPU Diagnostics ===')",
        "assert torch.cuda.is_available(), 'CRITICAL BLOCKER: GPU không khả dụng! Vui lòng bật GPU T4 trong Settings.'",
        "gpu_count = torch.cuda.device_count()",
        "print(f'Total GPUs Detected: {gpu_count}')",
        "for i in range(gpu_count):",
        "    print(f'  [GPU {i}] {torch.cuda.get_device_name(i)} (VRAM: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB)')",
        "",
        "# Nạp Kaggle Secrets (GitHub & Kaggle API)",
        "try:",
        "    from kaggle_secrets import UserSecretsClient",
        "    user_secrets = UserSecretsClient()",
        "    os.environ['KAGGLE_USERNAME'] = user_secrets.get_secret('KAGGLE_USERNAME') or ''",
        "    os.environ['KAGGLE_KEY'] = user_secrets.get_secret('KAGGLE_KEY') or ''",
        "    if os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY'):",
        "        print('✅ Kaggle API Credentials loaded successfully!')",
        "except Exception as e:",
        "    print(f'Notice: Kaggle API credentials not found ({e}). Final outputs will be saved to /kaggle/working/.')",
    ]))

    # Step 2: Clone or Update Repository
    cells.append(make_cell("markdown", [
        "### 2. Thiết lập Mã nguồn & Cài đặt Thư viện",
        "Tự động nạp GitHub Access Token (nếu có) để clone repo và cài đặt các thư viện phụ thuộc."
    ]))

    cells.append(make_cell("code", [
        "!pip install -q pyyaml datasets tqdm scipy kaggle",
        "",
        "import subprocess",
        "",
        "REPO_DIR = '/kaggle/working/llm-reasoning-from-scratch'",
        "repo_url = 'https://github.com/neyvuHN/llm-reasoning-from-scratch.git'",
        "",
        "try:",
        "    from kaggle_secrets import UserSecretsClient",
        "    user_secrets = UserSecretsClient()",
        "    gh_token = user_secrets.get_secret('GH_TOKEN') or user_secrets.get_secret('GITHUB_TOKEN')",
        "    if gh_token:",
        "        repo_url = f'https://{gh_token}@github.com/neyvuHN/llm-reasoning-from-scratch.git'",
        "        print('✅ Đã nạp GitHub Access Token thành công từ Kaggle Secrets!')",
        "except Exception as e:",
        "    print(f'Notice: Chạy với Public Repo URL ({e})')",
        "",
        "if not os.path.exists(REPO_DIR):",
        "    print('Cloning repository from GitHub...')",
        "    subprocess.run(['git', 'clone', repo_url, REPO_DIR], check=True)",
        "else:",
        "    print('Pulling latest updates from GitHub...')",
        "    subprocess.run(['git', '-C', REPO_DIR, 'pull'], check=True)",
        "",
        "os.chdir(REPO_DIR)",
        "if REPO_DIR not in sys.path:",
        "    sys.path.insert(0, REPO_DIR)",
        "print(f'Active Working Directory: {os.getcwd()}')",
        "!git log -1 --oneline",
    ]))

    # Step 3: Restore Datasets & Model Weights
    cells.append(make_cell("markdown", [
        "### 3. Phục hồi Dữ liệu & Trọng số Mô hình (13.77M Baseline & 90M Best M2)",
        "Tự động dò tìm và nạp trọng số mô hình từ các Kaggle Datasets đã gắn kết."
    ]))

    cells.append(make_cell("code", [
        "import glob, shutil, json, os",
        "",
        "# 1. Phục hồi Tokenizer",
        "local_tok_dir = 'artifacts/tokenizer'",
        "os.makedirs('artifacts', exist_ok=True)",
        "input_tok_candidates = glob.glob('/kaggle/input/**/vocab.json', recursive=True)",
        "if input_tok_candidates and not os.path.exists(os.path.join(local_tok_dir, 'vocab.json')):",
        "    shutil.copytree(os.path.dirname(input_tok_candidates[0]), local_tok_dir, dirs_exist_ok=True)",
        "    print('✅ Tokenizer restored successfully.')",
        "",
        "# 2. Phục hồi Trọng số Mô hình Baseline 13.77M (Pretrain trên Math)",
        "os.makedirs('checkpoints/sft_M2_checkpoints', exist_ok=True)",
        "w13m_target = 'checkpoints/sft_M2_checkpoints/sft_cot_m0_math_best_weights.pt'",
        "if not os.path.exists(w13m_target):",
        "    cands_13m = glob.glob('/kaggle/input/**/*sft_cot_m0_math_best_weights.pt', recursive=True) + \\",
        "                glob.glob('/kaggle/input/**/best_sft_cot_m0_math.pt', recursive=True) + \\",
        "                glob.glob('/kaggle/input/**/*sft_cot_m0_500k_best_weights.pt', recursive=True)",
        "    if cands_13m:",
        "        shutil.copyfile(cands_13m[0], w13m_target)",
        "        print(f'✅ Restored 13.77M Math Baseline weights from: {cands_13m[0]}')",
        "    else:",
        "        print('⚠️ Notice: 13.77M Math weights not found in input datasets. Will skip 13.77M evaluation if missing.')",
        "",
        "# 3. Phục hồi Trọng số Mô hình 90M Best M2",
        "os.makedirs('checkpoints/sft_90m_cot', exist_ok=True)",
        "w90m_target = 'checkpoints/sft_90m_cot/best_m2_90m_weights.pt'",
        "if not os.path.exists(w90m_target):",
        "    cands_90m = glob.glob('/kaggle/input/**/*best_m2_90m_weights.pt', recursive=True) + \\",
        "                glob.glob('/kaggle/input/**/*best_m2_90m.pt', recursive=True)",
        "    if cands_90m:",
        "        shutil.copyfile(cands_90m[0], w90m_target)",
        "        print(f'✅ Restored 90M SFT weights from: {cands_90m[0]}')",
        "    else:",
        "        raise FileNotFoundError('CRITICAL: 90M weights (best_m2_90m_weights.pt) not found in /kaggle/input!')",
        "",
        "# 4. Đảm bảo GSM8K Test Set trọn vẹn 1.319 câu",
        "test_file = 'data/processed/gsm8k_test.jsonl'",
        "os.makedirs('data/processed', exist_ok=True)",
        "need_download_gsm8k = True",
        "if os.path.exists(test_file):",
        "    with open(test_file, 'r', encoding='utf-8') as f:",
        "        line_count = sum(1 for _ in f)",
        "    if line_count >= 1300:",
        "        print(f'✅ Existing GSM8K Test file verified ready with {line_count} samples.')",
        "        need_download_gsm8k = False",
        "",
        "if need_download_gsm8k:",
        "    print('Downloading official GSM8K Test set (1,319 samples) from Hugging Face...')",
        "    from datasets import load_dataset",
        "    gsm8k_raw = load_dataset('openai/gsm8k', 'main', split='test')",
        "    with open(test_file, 'w', encoding='utf-8') as f:",
        "        for idx, item in enumerate(gsm8k_raw):",
        "            raw_a = item['answer']",
        "            parts = raw_a.rsplit('####', 1)",
        "            r_text = parts[0].strip() if len(parts) == 2 else ''",
        "            f_ans = parts[1].strip() if len(parts) == 2 else raw_a.strip()",
        "            entry = {",
        "                'source_index': idx,",
        "                'question': item['question'],",
        "                'reasoning': r_text,",
        "                'final_answer': f_ans,",
        "                'ground_truth_answer': f_ans,",
        "            }",
        "            f.write(json.dumps(entry) + '\\n')",
        "    print(f'✅ Generated official GSM8K Test set: {len(gsm8k_raw)} samples saved to {test_file}')",
    ]))

    # Step 4: Run Phase 7 Benchmark Engine
    cells.append(make_cell("markdown", [
        "### 4. Khởi Chạy Engine Đánh Giá Phase 7 (1.319 Câu GSM8K Test)",
        "Quy trình tự động hóa khép kín:",
        "- **Giai đoạn A:** Nạp mô hình 13.77M $\\to$ Chạy Greedy $T=0$ trên 1.319 câu $\\to$ Giải phóng VRAM hoàn toàn.",
        "- **Giai đoạn B:** Nạp mô hình 90M $\\to$ Chạy 13 chuỗi/câu ($T=0.0$, $T=0.2$, Pool $K=5$ tại $T=0.4$, $T=0.6$, Pool $K=5$ tại $T=0.8$).",
        "- **Bảo vệ Checkpoint:** Tự động ghi đè kết quả mỗi 25 câu vào `raw_test_incremental.jsonl`, không lo bị mất tiến trình."
    ]))

    cells.append(make_cell("code", [
        "!python -u -m src.evaluation.eval_phase7_benchmark \\",
        "    --config_13m configs/model.yaml \\",
        "    --weights_13m checkpoints/sft_M2_checkpoints/sft_cot_m0_math_best_weights.pt \\",
        "    --config_90m configs/model_90m.yaml \\",
        "    --weights_90m checkpoints/sft_90m_cot/best_m2_90m_weights.pt \\",
        "    --test_file data/processed/gsm8k_test.jsonl \\",
        "    --output_dir results/phase7 \\",
        "    --samples 1319",
    ]))

    # Step 5: Run Automated Analysis Engine
    cells.append(make_cell("markdown", [
        "### 5. Khởi Chạy Engine Phân Tích Tự Động (Reasoning Length & Rubric Error Analysis)",
        "Tự động tính toán tương quan chiều dài CoT (Mục 7.4), bóc tách 5 ca lỗi chuẩn rubric (Mục 7.5) và xuất bảng đối chuẩn chính thức."
    ]))

    cells.append(make_cell("code", [
        "!python -u scripts/analyze_phase7_results.py \\",
        "    --raw_predictions results/phase7/gsm8k_test_raw_predictions.jsonl \\",
        "    --summary_metrics results/phase7/phase7_summary_metrics.json \\",
        "    --tokenizer artifacts/tokenizer \\",
        "    --output_dir results/phase7",
    ]))

    # Step 6: Render Final Benchmark Report in Markdown
    cells.append(make_cell("markdown", [
        "### 6. Hiển Thị Báo Cáo Thực Nghiệm Tổng Kết Milestone 4"
    ]))

    cells.append(make_cell("code", [
        "from IPython.display import Markdown, display",
        "",
        "report_path = 'results/phase7/phase7_final_benchmark_report.md'",
        "if os.path.exists(report_path):",
        "    with open(report_path, 'r', encoding='utf-8') as f:",
        "        display(Markdown(f.read()))",
        "else:",
        "    print('Report not found at:', report_path)",
    ]))

    # Step 7: Packaging Deliverables
    cells.append(make_cell("markdown", [
        "### 7. Đóng Gói Bộ Deliverables Luận Văn Tốt Nghiệp",
        "Nén toàn bộ các file báo cáo, bảng dữ liệu CSV, JSON kết quả và error cases thành `phase7_final_deliverables.zip` sẵn sàng tải về máy."
    ]))

    cells.append(make_cell("code", [
        "import zipfile, os, shutil, json, subprocess",
        "",
        "zip_target = '/kaggle/working/phase7_final_deliverables.zip'",
        "files_to_pack = [",
        "    'results/phase7/phase7_final_benchmark_report.md',",
        "    'results/phase7/phase7_summary_metrics.json',",
        "    'results/phase7/reasoning_length_analysis.csv',",
        "    'results/phase7/temperature_curve.csv',",
        "    'results/phase7/gsm8k_test_raw_predictions.jsonl',",
        "    'reports/phase7_final_benchmark_report.md',",
        "    'checkpoints/sft_90m_cot/best_m2_90m_weights.pt',",
        "]",
        "",
        "with zipfile.ZipFile(zip_target, 'w', compression=zipfile.ZIP_DEFLATED) as zip_f:",
        "    for f_path in files_to_pack:",
        "        if os.path.exists(f_path):",
        "            arcname = os.path.relpath(f_path, os.getcwd())",
        "            zip_f.write(f_path, arcname=arcname)",
        "            print(f'  Added: {f_path} ({os.path.getsize(f_path) / 1024 / 1024:.2f} MB)')",
        "",
        "print(f'\\n✅ Hoàn tất! File deliverables sẵn sàng tại: {zip_target}')",
        "print(f'Kích thước file zip: {os.path.getsize(zip_target) / 1024 / 1024:.2f} MB')",
        "",
        "# Tùy chọn: Đồng bộ tự động lên Kaggle Dataset nếu có API Credentials",
        "if os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY'):",
        "    try:",
        "        print('\\n☁️ Đang đồng bộ deliverables lên Kaggle Dataset...')",
        "        staging_dir = '/kaggle/working/kaggle_staging_deliverables'",
        "        os.makedirs(staging_dir, exist_ok=True)",
        "        shutil.copyfile(zip_target, os.path.join(staging_dir, 'phase7_final_deliverables.zip'))",
        "        shutil.copyfile('results/phase7/phase7_final_benchmark_report.md', os.path.join(staging_dir, 'phase7_final_benchmark_report.md'))",
        "        dataset_slug = 'llm-reasoning-90m-final-deliverables'",
        "        meta_path = os.path.join(staging_dir, 'dataset-metadata.json')",
        "        with open(meta_path, 'w') as mf:",
        "            json.dump({",
        "                'title': 'LLM Reasoning 90M Final Deliverables',",
        "                'id': f\"{os.environ['KAGGLE_USERNAME']}/{dataset_slug}\",",
        "                'licenses': [{'name': 'apache-2.0'}]",
        "            }, mf, indent=2)",
        "        res = subprocess.run(['kaggle', 'datasets', 'version', '-p', staging_dir, '-m', 'Final Phase 7 Benchmark Deliverables', '-d'], capture_output=True, text=True)",
        "        if res.returncode != 0 and 'not found' in res.stderr.lower():",
        "            subprocess.run(['kaggle', 'datasets', 'create', '-p', staging_dir, '-d'], check=True)",
        "            print('✅ Created new Kaggle Dataset for final deliverables!')",
        "        else:",
        "            print('✅ Updated existing Kaggle Dataset with final deliverables!')",
        "    except Exception as e:",
        "        print(f'Kaggle Cloud sync notice: {e}')",
    ]))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def main():
    target_path = "notebooks/11_90m_session4_phase7_benchmark.ipynb"
    nb = create_phase7_notebook()
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"✅ Generated Notebook 11: {target_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
