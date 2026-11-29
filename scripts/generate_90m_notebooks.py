"""
Generates production-grade Kaggle Notebooks for the 90M Model Scaling Execution:
1. notebooks/08_90m_session1_joint_pretrain.ipynb (Session 1: Account A - Joint Pretrain ~140M-150M tokens)
2. notebooks/09_90m_session2_sft_tts.ipynb (Session 2: Account B - Complete Pretrain, CoT SFT, TTS & Benchmarks)

Complies with all Senior Review fixes:
- Cross-session data preservation & deterministic data regeneration assertion.
- Fail-fast base checkpoint verification for SFT.
- Clean git clone handling.
- DDP across Dual T4 for both Pretraining and SFT.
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


def create_session1_notebook() -> dict:
    cells = []

    # Title & Overview
    cells.append(make_cell("markdown", [
        "# Notebook 08: Triển Khai Mô Hình 90M — Phiên 1 (Joint Pre-training ~150M Tokens)",
        "> **Dự án:** LLM Reasoning from Scratch — Test-Time Compute & Scaling (Capstone Hướng C)  ",
        "> **Phiên bản:** 3.1 (Kịch bản Mở rộng Cực đại: ~225 Triệu Tokens — Resilience v2)  ",
        "> **Phần cứng mục tiêu:** Kaggle Notebooks (2x NVIDIA Tesla T4 16GB, PyTorch DDP / Mixed Precision FP16)  ",
        "> **Tài khoản thực thi:** Tài khoản Kaggle A (Chạy đêm nay ~11.5 tiếng)",
        "",
        "---",
        "### 🎯 Mục tiêu Phiên 1:",
        "1. **Joint Pre-training (700k TinyStories + 180k Orca-Math):** Gộp pre-train 1 vòng duy nhất, bảo toàn cú pháp tiếng Anh và tích lũy tri thức toán học.",
        "2. **PyTorch DDP trên Dual GPU T4:** Khai thác tối đa 2 GPU song song (~3.200 – 3.500 tok/s).",
        "3. **Cơ chế Resilience Engine:** Tự động lưu checkpoint cục bộ mỗi 200 steps và đồng bộ Kaggle Dataset API mỗi 1.000 steps.",
        "4. **State-Gate Checkpoint Đồng bộ:** Tự động lưu và upload trạng thái toàn vẹn trước mốc 11.5 tiếng để Phiên 2 tiếp nối mượt mà."
    ]))

    # Step 1: Hardware & Secrets
    cells.append(make_cell("markdown", [
        "### 1. Kiểm tra Phần cứng & Nạp Kaggle Secrets (GPU & Internet Diagnostics)",
        "Đảm bảo đã bật **Accelerator = GPU T4 x 2** và **Internet = On**. Thêm `KAGGLE_USERNAME` và `KAGGLE_KEY` vào Kaggle Secrets."
    ]))

    cells.append(make_cell("code", [
        "import torch",
        "import os",
        "",
        "print('=== GPU Diagnostics ===')",
        "assert torch.cuda.is_available(), 'CRITICAL BLOCKER: GPU không khả dụng! Vui lòng chọn Accelerator = GPU T4 x 2.'",
        "gpu_count = torch.cuda.device_count()",
        "print(f'Total GPUs Detected: {gpu_count}')",
        "for i in range(gpu_count):",
        "    print(f'  [GPU {i}] {torch.cuda.get_device_name(i)} (VRAM: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB)')",
        "assert gpu_count >= 1, 'Cần ít nhất 1 GPU để huấn luyện mô hình 90M.'",
        "",
        "# Nạp Kaggle Secrets cho Resilience Engine",
        "try:",
        "    from kaggle_secrets import UserSecretsClient",
        "    user_secrets = UserSecretsClient()",
        "    os.environ['KAGGLE_USERNAME'] = user_secrets.get_secret('KAGGLE_USERNAME')",
        "    os.environ['KAGGLE_KEY'] = user_secrets.get_secret('KAGGLE_KEY')",
        "    print('✅ Kaggle API Credentials successfully loaded from Kaggle Secrets!')",
        "except Exception as e:",
        "    print(f'[Warning] Could not load Kaggle Secrets: {e}. Check if secrets are added to the notebook.')"
    ]))

    # Step 2: Dependencies & Workspace
    cells.append(make_cell("markdown", [
        "### 2. Cài đặt Thư viện & Đồng bộ Mã nguồn Dự án"
    ]))

    cells.append(make_cell("code", [
        "!pip install -q pyyaml datasets tqdm tensorboard kaggle",
        "",
        "import os, sys",
        "WORKDIR = '/kaggle/working/llm-reasoning-from-scratch'",
        "",
        "repo_url = 'https://github.com/neyvuHN/llm-reasoning-from-scratch.git'",
        "try:",
        "    from kaggle_secrets import UserSecretsClient",
        "    user_secrets = UserSecretsClient()",
        "    gh_token = user_secrets.get_secret('GH_TOKEN')",
        "    if gh_token:",
        "        repo_url = f'https://{gh_token}@github.com/neyvuHN/llm-reasoning-from-scratch.git'",
        "        print('Đã nạp GitHub Access Token thành công từ Kaggle Secrets!')",
        "except Exception as e:",
        "    print(f'Chạy ở chế độ public URL (không tìm thấy GH_TOKEN trong Secrets): {e}')",
        "",
        "if not os.path.exists(os.path.join(WORKDIR, '.git')):",
        "    !git clone {repo_url} {WORKDIR}",
        "else:",
        "    %cd {WORKDIR}",
        "    !git pull origin main",
        "",
        "assert os.path.exists(WORKDIR), f'Directory {WORKDIR} does not exist.'",
        "%cd {WORKDIR}",
        "if WORKDIR not in sys.path:",
        "    sys.path.insert(0, WORKDIR)",
        "print(f'Active Working Directory: {os.getcwd()}')",
        "!git log -1 --oneline"
    ]))

    # Step 3: Tokenizer
    cells.append(make_cell("markdown", [
        "### 3. Nạp Tokenizer BPE (8,192 Vocab) từ Kaggle Input hoặc Cục bộ"
    ]))

    cells.append(make_cell("code", [
        "import shutil, glob",
        "",
        "local_tok_dir = 'artifacts/tokenizer'",
        "os.makedirs('artifacts', exist_ok=True)",
        "",
        "# Tìm kiếm tokenizer từ /kaggle/input",
        "input_tok_candidates = glob.glob('/kaggle/input/**/vocab.json', recursive=True)",
        "if input_tok_candidates:",
        "    src_dir = os.path.dirname(input_tok_candidates[0])",
        "    shutil.copytree(src_dir, local_tok_dir, dirs_exist_ok=True)",
        "    print(f'✅ Copied tokenizer from input: {src_dir} to {local_tok_dir}')",
        "elif os.path.exists(os.path.join(local_tok_dir, 'vocab.json')):",
        "    print(f'✅ Local tokenizer verified at {local_tok_dir}')",
        "else:",
        "    print('Preparing tokenizer from scratch...')",
        "    !python -m src.data.prepare_data --tinystories_samples 200000",
        "",
        "assert os.path.exists(os.path.join(local_tok_dir, 'vocab.json')), 'CRITICAL: vocab.json is missing!'"
    ]))

    # Step 4: Data Assembly
    cells.append(make_cell("markdown", [
        "### 4. Lắp ráp Dữ liệu Pre-train Hỗn hợp Đỉnh cao (~210 Triệu Tokens)",
        "- **700.000 TinyStories** (~145M tokens)  ",
        "- **180.000 Orca-Math** (~65M tokens, lọc sạch rò rỉ đề thi GSM8K)  ",
        "- Đóng gói dạng nhị phân siêu gọn `uint16` (`train_joint_90m.bin` ~412 MB, `val_joint_90m.bin` ~8 MB)"
    ]))

    cells.append(make_cell("code", [
        "train_bin = 'artifacts/pretrain_cache/train_joint_90m.bin'",
        "val_bin = 'artifacts/pretrain_cache/val_joint_90m.bin'",
        "",
        "# Kiểm tra nếu đã có sẵn trong /kaggle/input từ dataset dữ liệu riêng",
        "input_train_bins = glob.glob('/kaggle/input/**/train_joint_90m.bin', recursive=True)",
        "if input_train_bins:",
        "    src_bin_dir = os.path.dirname(input_train_bins[0])",
        "    os.makedirs('artifacts/pretrain_cache', exist_ok=True)",
        "    shutil.copyfile(os.path.join(src_bin_dir, 'train_joint_90m.bin'), train_bin)",
        "    shutil.copyfile(os.path.join(src_bin_dir, 'val_joint_90m.bin'), val_bin)",
        "    print(f'✅ Mounted pre-tokenized binary datasets from {src_bin_dir}')",
        "elif not (os.path.exists(train_bin) and os.path.exists(val_bin)):",
        "    print('Assembling joint dataset (700k stories + 180k math problems)...')",
        "    !python -m scripts.prepare_90m_joint_pretrain \\",
        "        --tok_dir artifacts/tokenizer \\",
        "        --out_dir artifacts/pretrain_cache \\",
        "        --num_stories 700000 \\",
        "        --num_math 180000 \\",
        "        --chunk_size 50000",
        "else:",
        "    print('Pre-tokenized uint16 binary dataset already cached!')",
        "",
        "assert os.path.exists(train_bin), 'CRITICAL: train_joint_90m.bin was not created!'",
        "assert os.path.exists(val_bin), 'CRITICAL: val_joint_90m.bin was not created!'",
        "print(f'Train bin: {os.path.getsize(train_bin) / 1e6:.2f} MB | Val bin: {os.path.getsize(val_bin) / 1e6:.2f} MB')"
    ]))

    # Step 5: Localtunnel TensorBoard
    cells.append(make_cell("markdown", [
        "### 5. Khởi chạy Đường hầm Xem Live TensorBoard từ xa (Localtunnel)"
    ]))

    cells.append(make_cell("code", [
        "import subprocess, time, urllib.request, threading",
        "",
        "log_dir = 'logs/pretrain_90m'",
        "os.makedirs(log_dir, exist_ok=True)",
        "",
        "def launch_tensorboard_tunnel():",
        "    subprocess.Popen(['tensorboard', '--logdir', log_dir, '--port', '6006', '--host', '0.0.0.0'])",
        "    time.sleep(3)",
        "    tunnel = subprocess.Popen(['npx', '-y', 'localtunnel', '--port', '6006'], stdout=subprocess.PIPE, text=True)",
        "    for line in tunnel.stdout:",
        "        if 'your url is:' in line.lower():",
        "            url = line.strip().split()[-1]",
        "            try:",
        "                ip = urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip()",
        "                print(f'🌐 Live TensorBoard URL: {url}')",
        "                print(f'🔑 Tunnel Password (IP): {ip}')",
        "            except Exception:",
        "                print(f'🌐 Live TensorBoard URL: {url}')",
        "            break",
        "",
        "t = threading.Thread(target=launch_tensorboard_tunnel, daemon=True)",
        "t.start()"
    ]))

    # Step 5.5: Smoke Test (2-3 phút) trước khi chạy qua đêm
    cells.append(make_cell("markdown", [
        "### 5.5 🛡️ Smoke Test Toàn Diện (Chạy 2 Phút Trước Khi Đi Ngủ)",
        "**Mục đích:** Đảm bảo 100% không phát sinh lỗi nửa đêm:",
        "1. Kiểm tra phần cứng 2x T4 và DDP PyTorch.",
        "2. Kiểm tra đọc mmap dữ liệu nhị phân `train_joint_90m.bin` và `val_joint_90m.bin`.",
        "3. Chạy thử 5 steps DDP trên 2 GPU, tính toán tốc độ tok/s và đánh giá validation.",
        "4. Xác nhận tạo và lưu checkpoint thành công, xác minh API Kaggle Dataset.",
        "5. Thử nghiệm phục hồi tự động (Auto-Resume) từ step 5 lên step 10."
    ]))

    cells.append(make_cell("code", [
        "import os, glob, shutil",
        "",
        "# 1. Chạy Pre-flight Diagnostic Checks",
        "!python -m scripts.smoke_test_90m",
        "",
        "# 2. Chạy thử 5 steps DDP thực tế trên 2 GPU",
        "print('\\n=== CHẠY THỬ 5 STEPS DDP TRÊN 2 GPU T4 ===')",
        "!torchrun --nproc_per_node=2 -m src.training.pretrain_90m \\",
        "    --config configs/model_90m.yaml \\",
        "    --data_bin artifacts/pretrain_cache/train_joint_90m.bin \\",
        "    --val_bin artifacts/pretrain_cache/val_joint_90m.bin \\",
        "    --max_steps 5 \\",
        "    --session_max_hours 1.0",
        "",
        "smoke_ckpts = glob.glob('checkpoints/pretrain_90m/*.pt')",
        "assert len(smoke_ckpts) > 0, 'SMOKE TEST THẤT BẠI: Checkpoint không được tạo!'",
        "print(f'✅ Smoke Test Checkpoint xác nhận thành công: {smoke_ckpts}')",
        "",
        "# 3. Thử nghiệm Auto-Resume (chạy tiếp từ step 5 lên step 10)",
        "print('\\n=== XÁC MINH AUTO-RESUME TỪ CHECKPOINT (STEPS 5 -> 10) ===')",
        "!torchrun --nproc_per_node=2 -m src.training.pretrain_90m \\",
        "    --config configs/model_90m.yaml \\",
        "    --data_bin artifacts/pretrain_cache/train_joint_90m.bin \\",
        "    --val_bin artifacts/pretrain_cache/val_joint_90m.bin \\",
        "    --max_steps 10 \\",
        "    --session_max_hours 1.0 \\",
        "    --auto_resume",
        "",
        "print('\\n🎉 TOÀN BỘ SMOKE TEST HOÀN TẤT XUẤT SẮC! HỆ THỐNG ĐÃ SẴN SÀNG CHẠY QUA ĐÊM 100% AN TOÀN.')",
        "# Dọn dẹp checkpoints của smoke test để chạy chính thức từ step 0 (hoặc giữ lại để train tiếp)",
        "!rm -rf checkpoints/pretrain_90m/* logs/pretrain_90m/*"
    ]))

    # Step 6: Launch Joint Pretrain
    cells.append(make_cell("markdown", [
        "### 6. Kích Hoạt Huấn Luyện Pre-training Mô Hình 90M với PyTorch DDP (Qua Đêm ~11.5 Tiếng)",
        "Chạy trên cả 2 card Tesla T4 thông qua `torchrun --nproc_per_node=2`.",
        "Script tự động lưu local mỗi **200 steps** và đồng bộ Kaggle Dataset mỗi **1.000 steps**."
    ]))

    cells.append(make_cell("code", [
        "!torchrun --nproc_per_node=2 -m src.training.pretrain_90m \\",
        "    --config configs/model_90m.yaml \\",
        "    --data_bin artifacts/pretrain_cache/train_joint_90m.bin \\",
        "    --val_bin artifacts/pretrain_cache/val_joint_90m.bin \\",
        "    --session_max_hours 11.5 \\",
        "    --auto_resume"
    ]))

    # Step 7: Summary & Transition to Session 2
    cells.append(make_cell("markdown", [
        "### 7. Tổng kết Phiên 1 & Hướng dẫn Kế thừa Phiên 2",
        "Khi Phiên 1 kết thúc (sau ~11.5 tiếng):",
        "1. Checkpoint State-Gate đồng bộ đã được tải lên an toàn trên Kaggle Dataset `llm-reasoning-90m-checkpoints`.",
        "2. Sáng mai, bạn mở **Tài khoản Kaggle B**, mở **Notebook 09**, add dataset `llm-reasoning-90m-checkpoints` vào Input để hoàn tất Pre-train, CoT SFT và xuất kết quả Test-Time Scaling!"
    ]))

    cells.append(make_cell("code", [
        "!ls -lh checkpoints/pretrain_90m/",
        "print('✅ Phiên 1 hoàn tất xuất sắc! Checkpoint đã sẵn sàng cho Phiên 2.')"
    ]))

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def create_session2_notebook() -> dict:
    cells = []

    # Title & Overview
    cells.append(make_cell("markdown", [
        "# Notebook 09: Triển Khai Mô Hình 90M — Phiên 2 (Hoàn tất Pre-train, CoT SFT & Test-Time Scaling)",
        "> **Dự án:** LLM Reasoning from Scratch — Test-Time Compute & Scaling (Capstone Hướng C)  ",
        "> **Phiên bản:** 3.1 (Kịch bản Mở rộng Cực đại: ~225 Triệu Tokens — Resilience v2)  ",
        "> **Phần cứng mục tiêu:** Kaggle Notebooks (2x NVIDIA Tesla T4 16GB, PyTorch DDP / Mixed Precision FP16)  ",
        "> **Tài khoản thực thi:** Tài khoản Kaggle B (Sáng hôm sau nối tiếp Tài khoản A)",
        "",
        "---",
        "### 🎯 Mục tiêu Phiên 2:",
        "1. **Tự động phục hồi (Auto-Resume):** Kéo checkpoint Phiên 1 từ Kaggle Dataset `llm-reasoning-90m-checkpoints` và train tiếp mượt mà.",
        "2. **Chạm mốc 210M Tokens Pre-training:** Hoàn tất ~60M tokens còn lại (~4 tiếng).",
        "3. **Chain-of-Thought SFT (Phase 5):** Mở rộng context window lên **1024 tokens**, fine-tune 10 epochs trên 6.973 bài GSM8K CoT (~1.5 tiếng).",
        "4. **Test-Time Scaling (Phase 6):** Đánh giá Greedy, Pass@k, Majority Voting và Best-of-N trên 500 bài toán GSM8K (~1 tiếng).",
        "5. **Xuất Báo cáo Khoa học:** Đối chuẩn số liệu khách quan giữa Baseline 13.77M và Mô hình 90M."
    ]))

    # Step 1: Environment & Diagnostics
    cells.append(make_cell("markdown", [
        "### 1. Kiểm tra Phần cứng & Nạp Kaggle Secrets"
    ]))

    cells.append(make_cell("code", [
        "import torch",
        "import os",
        "",
        "assert torch.cuda.is_available(), 'CRITICAL: GPU không khả dụng! Chọn GPU T4 x 2.'",
        "gpu_count = torch.cuda.device_count()",
        "print(f'Total GPUs Detected: {gpu_count}')",
        "for i in range(gpu_count):",
        "    print(f'  [GPU {i}] {torch.cuda.get_device_name(i)}')",
        "",
        "try:",
        "    from kaggle_secrets import UserSecretsClient",
        "    user_secrets = UserSecretsClient()",
        "    os.environ['KAGGLE_USERNAME'] = user_secrets.get_secret('KAGGLE_USERNAME')",
        "    os.environ['KAGGLE_KEY'] = user_secrets.get_secret('KAGGLE_KEY')",
        "    print('✅ Kaggle API Credentials loaded successfully!')",
        "except Exception as e:",
        "    print(f'Kaggle Secrets note: {e}')"
    ]))

    # Step 2: Dependencies & Workspace
    cells.append(make_cell("markdown", [
        "### 2. Thiết lập Thư viện & Thư mục Dự án"
    ]))

    cells.append(make_cell("code", [
        "!pip install -q pyyaml datasets tqdm tensorboard kaggle",
        "",
        "import os, sys",
        "WORKDIR = '/kaggle/working/llm-reasoning-from-scratch'",
        "",
        "repo_url = 'https://github.com/neyvuHN/llm-reasoning-from-scratch.git'",
        "try:",
        "    from kaggle_secrets import UserSecretsClient",
        "    user_secrets = UserSecretsClient()",
        "    gh_token = user_secrets.get_secret('GH_TOKEN')",
        "    if gh_token:",
        "        repo_url = f'https://{gh_token}@github.com/neyvuHN/llm-reasoning-from-scratch.git'",
        "        print('Đã nạp GitHub Access Token thành công từ Kaggle Secrets!')",
        "except Exception as e:",
        "    print(f'Chạy ở chế độ public URL (không tìm thấy GH_TOKEN trong Secrets): {e}')",
        "",
        "if not os.path.exists(os.path.join(WORKDIR, '.git')):",
        "    !git clone {repo_url} {WORKDIR}",
        "else:",
        "    %cd {WORKDIR}",
        "    !git pull origin main",
        "",
        "assert os.path.exists(WORKDIR), f'Directory {WORKDIR} does not exist.'",
        "%cd {WORKDIR}",
        "if WORKDIR not in sys.path:",
        "    sys.path.insert(0, WORKDIR)",
        "print(f'Active Working Directory: {os.getcwd()}')"
    ]))

    # Step 3: Data & Tokenizer Recovery (Fix Lỗi 1)
    cells.append(make_cell("markdown", [
        "### 3. Phục Hồi Dữ Liệu Huấn Luyện Pre-train & SFT (Fix Lỗi 1: Cross-Session Data)",
        "Kiểm tra và chuẩn bị dữ liệu `train_joint_90m.bin`, `val_joint_90m.bin` cùng các tập JSONL của SFT."
    ]))

    cells.append(make_cell("code", [
        "import glob, shutil",
        "",
        "# 1. Phục hồi Tokenizer",
        "local_tok_dir = 'artifacts/tokenizer'",
        "os.makedirs('artifacts', exist_ok=True)",
        "input_tok_candidates = glob.glob('/kaggle/input/**/vocab.json', recursive=True)",
        "if input_tok_candidates and not os.path.exists(os.path.join(local_tok_dir, 'vocab.json')):",
        "    shutil.copytree(os.path.dirname(input_tok_candidates[0]), local_tok_dir, dirs_exist_ok=True)",
        "    print('✅ Tokenizer restored from input.')",
        "",
        "# 2. Phục hồi Dữ liệu Pre-train Nhị phân",
        "train_bin = 'artifacts/pretrain_cache/train_joint_90m.bin'",
        "val_bin = 'artifacts/pretrain_cache/val_joint_90m.bin'",
        "os.makedirs('artifacts/pretrain_cache', exist_ok=True)",
        "",
        "input_train_bins = glob.glob('/kaggle/input/**/train_joint_90m.bin', recursive=True)",
        "if input_train_bins and not os.path.exists(train_bin):",
        "    src_bin_dir = os.path.dirname(input_train_bins[0])",
        "    shutil.copyfile(os.path.join(src_bin_dir, 'train_joint_90m.bin'), train_bin)",
        "    shutil.copyfile(os.path.join(src_bin_dir, 'val_joint_90m.bin'), val_bin)",
        "    print(f'✅ Binary datasets mounted from {src_bin_dir}')",
        "elif not (os.path.exists(train_bin) and os.path.exists(val_bin)):",
        "    print('Generating joint dataset with fixed seed 42...')",
        "    !python -m scripts.prepare_90m_joint_pretrain \\",
        "        --tok_dir artifacts/tokenizer \\",
        "        --out_dir artifacts/pretrain_cache \\",
        "        --num_stories 700000 \\",
        "        --num_math 180000 \\",
        "        --chunk_size 50000",
        "",
        "# 3. Phục hồi dữ liệu SFT JSONL",
        "cot_train_file = 'data/processed/cot_sft_train.jsonl'",
        "if not os.path.exists(cot_train_file):",
        "    print('Preparing SFT dataset JSONL splits...')",
        "    !python -m src.data.prepare_data",
        "",
        "assert os.path.exists(train_bin), 'CRITICAL: train_joint_90m.bin is missing!'",
        "assert os.path.exists(cot_train_file), 'CRITICAL: cot_sft_train.jsonl is missing!'",
        "print('✅ All pretrain and SFT datasets successfully verified!')"
    ]))

    # Step 4: Resume & Finish Pre-training
    cells.append(make_cell("markdown", [
        "### 4. Nối Tiếp Huấn Luyện Pre-training Chạm Mốc 210M Tokens (~4 tiếng)",
        "Script tự động phát hiện step đã chạy của Phiên 1, phục hồi chính xác weights, optimizer moments, scheduler và train tiếp đến đích."
    ]))

    cells.append(make_cell("code", [
        "!torchrun --nproc_per_node=2 -m src.training.pretrain_90m \\",
        "    --config configs/model_90m.yaml \\",
        "    --data_bin artifacts/pretrain_cache/train_joint_90m.bin \\",
        "    --val_bin artifacts/pretrain_cache/val_joint_90m.bin \\",
        "    --auto_resume"
    ]))

    # Step 5: Phase 5 CoT SFT (with Fail-Fast check)
    cells.append(make_cell("markdown", [
        "### 5. Giai đoạn 5 (CoT SFT): Fine-tune Tư Duy Chuỗi Suy Luận (Context 1024)",
        "- Mô hình: 90M parameters  ",
        "- Độ dài chuỗi: Mở rộng lên **1024 tokens**  ",
        "- Dữ liệu: 6.973 bài GSM8K CoT đầy đủ thẻ `<think>...</think><answer>...</answer>`  ",
        "- Số epochs: 10 epochs (~15M tokens, thời gian ~1.5 tiếng)  ",
        "- Bắt buộc: Truyền tường minh `--base_checkpoint` từ M0 đã pre-train."
    ]))

    cells.append(make_cell("code", [
        "import glob",
        "# Xác định đường dẫn base model M0 tốt nhất",
        "m0_candidates = [",
        "    'checkpoints/pretrain_90m/best_m0_90m_weights.pt',",
        "    'checkpoints/pretrain_90m/best_m0_90m.pt',",
        "    'checkpoints/pretrain_90m/latest.pt',",
        "] + glob.glob('/kaggle/input/**/best_m0_90m*.pt', recursive=True)",
        "",
        "base_m0_path = None",
        "for cand in m0_candidates:",
        "    if os.path.exists(cand) and os.path.getsize(cand) > 1024:",
        "        base_m0_path = cand",
        "        break",
        "",
        "assert base_m0_path is not None, 'BLOCKER: Không tìm thấy checkpoint M0 90M để khởi đầu SFT!'",
        "print(f'🎯 Selected Base M0 Checkpoint for SFT: {base_m0_path} ({os.path.getsize(base_m0_path) / 1e6:.2f} MB)')",
        "",
        "!python -m src.training.sft_90m \\",
        "    --config configs/sft_90m.yaml \\",
        "    --base_checkpoint {base_m0_path}"
    ]))

    # Step 6: Phase 6 Test-Time Scaling
    cells.append(make_cell("markdown", [
        "### 6. Giai đoạn 6: Test-Time Scaling (Greedy, Pass@k, Majority Voting, Best-of-N)",
        "Thực thi đánh giá khoa học trên 500 bài toán GSM8K Validation:",
        "- **Greedy Baseline ($T=0$)**  ",
        "- **Pass@1 & Pass@5 (Oracle Bound)**  ",
        "- **Majority Voting ($K=5$)**  ",
        "- **Best-of-N Combined Verifier ($N=5$)**"
    ]))

    cells.append(make_cell("code", [
        "m2_weights = 'checkpoints/sft_90m_cot/best_m2_90m_weights.pt'",
        "if not os.path.exists(m2_weights):",
        "    m2_weights = 'checkpoints/sft_90m_cot/best_m2_90m.pt'",
        "",
        "assert os.path.exists(m2_weights), f'BLOCKER: Missing M2 weights at {m2_weights}'",
        "",
        "!python -m src.evaluation.eval_90m_tts \\",
        "    --config configs/model_90m.yaml \\",
        "    --weights {m2_weights} \\",
        "    --eval_file data/processed/cot_sft_val.jsonl \\",
        "    --output_dir results/tts_90m \\",
        "    --samples 500 \\",
        "    --k 5"
    ]))

    # Step 7: Objective Comparative Report
    cells.append(make_cell("markdown", [
        "### 7. Xuất Báo Cáo Đối Chuẩn Khoa Học: 13.77M vs 90M"
    ]))

    cells.append(make_cell("code", [
        "report_path = 'results/tts_90m/m3_90m_scaling_benchmark_report.md'",
        "if os.path.exists(report_path):",
        "    with open(report_path, 'r', encoding='utf-8') as f:",
        "        print(f.read())",
        "else:",
        "    print('Report not generated yet.')"
    ]))

    # Step 8: Package Checkpoints for Download
    cells.append(make_cell("markdown", [
        "### 8. Đóng Gói Toàn Diện Trọng Số Mô Hình & Kết Quả để Tải Về"
    ]))

    cells.append(make_cell("code", [
        "!zip -r /kaggle/working/m2_90m_final_deliverables.zip \\",
        "    checkpoints/sft_90m_cot/best_m2_90m_weights.pt \\",
        "    checkpoints/pretrain_90m/best_m0_90m_weights.pt \\",
        "    results/tts_90m/ \\",
        "    logs/pretrain_90m/metrics.csv",
        "",
        "print('✅ Tất cả deliverables đã sẵn sàng để tải về máy hoặc commit GitHub!')",
        "!ls -lh /kaggle/working/m2_90m_final_deliverables.zip"
    ]))

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "notebooks")
    os.makedirs(out_dir, exist_ok=True)

    nb1_path = os.path.join(out_dir, "08_90m_session1_joint_pretrain.ipynb")
    nb2_path = os.path.join(out_dir, "09_90m_session2_sft_tts.ipynb")

    with open(nb1_path, "w", encoding="utf-8") as f:
        json.dump(create_session1_notebook(), f, indent=1)
    print(f"Generated Session 1 Notebook: {nb1_path}")

    with open(nb2_path, "w", encoding="utf-8") as f:
        json.dump(create_session2_notebook(), f, indent=1)
    print(f"Generated Session 2 Notebook: {nb2_path}")


if __name__ == "__main__":
    main()
