"""
Script to generate 06-test-time-scaling.ipynb and 06_reasoning_evaluation.ipynb
"""

import json
import os

def create_notebook():
    cells = []

    # -------------------------------------------------------------
    # Cell 0: Header Markdown
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Notebook 06: Test-Time Scaling (Milestone 3) — Greedy, Majority Voting & Best-of-N\n",
            "\n",
            "Notebook này triển khai toàn diện **Giai đoạn 6 (Test-Time Scaling)** trong Đồ án Capstone **Hướng C: Reasoning & Test-Time Compute** trên **Kaggle Notebooks (GPU NVIDIA Tesla T4)** hoặc môi trường Local.\n",
            "\n",
            "### 🎯 Mục tiêu Khoa học (Tham chiếu Master Plan §1.4.6 & Giai đoạn 6):\n",
            "1. **Hỗ trợ 2 luồng Base Model & Cô lập Thí nghiệm (RUN_TAG Isolation):**\n",
            "   - `BASE_VARIANT = '500k'`: Mô hình $M2_{\\text{500k}}$ fine-tune từ Base Model TinyStories 500k.\n",
            "   - `BASE_VARIANT = 'math'`: Mô hình $M2_{\\text{math}}$ fine-tune từ Base Model Pretrain Toán học.\n",
            "   - `EVAL_SPLIT = 'val'` (500 mẫu) hoặc `'test'` (1.319 mẫu official test).\n",
            "   - Kết quả được ghi độc lập theo `RUN_TAG = f'm2_{BASE_VARIANT}_{EVAL_SPLIT}'`, triệt tiêu hoàn toàn nguy cơ ghi đè giữa validation và test.\n",
            "2. **6.1 Greedy Baseline ($T=0.0$, Argmax, $N=1$):**\n",
            "   - Đo lường accuracy nền tảng, độ trễ (latency), và số token sinh ra.\n",
            "3. **6.2 Majority Voting (Self-Consistency, Wang et al.):**\n",
            "   - Cấu hình sampling chuẩn: `temperature=0.8`, `top_p=0.95`, `max_new_tokens=256`, seeds `[42, 43, 44, 45, 46]`.\n",
            "   - Khảo sát ngân sách test-time $K \\in \\{1, 3, 5\\}$.\n",
            "   - Luật hòa thuần túy (Pure baseline tie-breaker): Chọn candidate xuất hiện sớm nhất theo thứ tự cố định trong pool (`first-seen`, §1.4.6).\n",
            "   - Phân tách rõ ràng giữa biểu quyết **Flexible** (chỉ số chính) và **Strict** (chỉ số phụ tuân thủ cấu trúc).\n",
            "4. **6.3 Best-of-N Reranking với Multi-Tier Verifiers (Cobbe et al., Lightman et al.):**\n",
            "   - Dùng **chính candidate pool** của Voting để rerank ($N \\in \\{1, 3, 5\\}$), bảo đảm so sánh công bằng tuyệt đối.\n",
            "   - Lọc sạch candidate không hợp lệ trước khi xếp hạng (đảm bảo invalid candidate không bao giờ thắng).\n",
            "   - **Version 1 (Format Verifier):** Đánh giá độ tuân thủ cấu trúc thẻ `<think>...</think><answer>...</answer>`.\n",
            "   - **Version 2 (Arithmetic Verifier):** Trích xuất phương trình mạnh mẽ (hỗ trợ số âm, dấu phẩy phân cách, lũy thừa, ngoặc đơn, ký hiệu `×`, `÷`) và phân tích an toàn bằng AST.\n",
            "   - **Version 3 (Combined Verifier):** $S(y) = w_f F(y) + w_a A(y) + w_c C(y)$ kết hợp Format, Số học và Mức độ đồng thuận (Ensemble Agreement).\n",
            "5. **6.4 Đánh giá Chỉ số Đúng chuẩn Khoa học:**\n",
            "   - Phân biệt rõ ràng **Observed Pass@k** (Oracle upper bound) vs **Voting Accuracy** vs **Best-of-N Accuracy**.\n",
            "   - Đo lường trade-off: Accuracy vs Latency và Accuracy vs Token Count.\n",
            "6. **Giám sát Thời gian thực:**\n",
            "   - TensorBoard tích hợp qua **Localtunnel Non-blocking Thread** và ghi logs sự kiện theo từng batch mẫu đánh giá."
        ]
    })

    # -------------------------------------------------------------
    # Cell 1: Environment & Hardware Diagnostics
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### 1. Thiết lập Môi trường & Chẩn đoán Phần cứng (GPU Diagnostics)\n"]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import torch\n",
            "\n",
            "print('CUDA Available:', torch.cuda.is_available())\n",
            "if torch.cuda.is_available():\n",
            "    print(f'GPU Device: {torch.cuda.get_device_name(0)}')\n",
            "    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n",
            "    print(f'Total VRAM: {vram_gb:.2f} GB')\n",
            "else:\n",
            "    print('⚠️ Running on CPU mode.')\n",
            "\n",
            "!nvidia-smi\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 2: Dependencies & Git Repository Synchronization
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### 2. Cài đặt Thư viện & Đồng bộ Mã nguồn Repository\n"]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Cài đặt các gói phụ thuộc cần thiết\n",
            "!pip install -q pyyaml datasets tqdm tensorboard matplotlib pandas\n",
            "\n",
            "import os, sys\n",
            "WORKDIR = '/kaggle/working/llm-reasoning-from-scratch'\n",
            "\n",
            "if os.path.exists('/kaggle/working'):\n",
            "    repo_url = 'https://github.com/neyvuHN/llm-reasoning-from-scratch.git'\n",
            "    try:\n",
            "        from kaggle_secrets import UserSecretsClient\n",
            "        user_secrets = UserSecretsClient()\n",
            "        gh_token = user_secrets.get_secret('GH_TOKEN')\n",
            "        if gh_token:\n",
            "            repo_url = f'https://{gh_token}@github.com/neyvuHN/llm-reasoning-from-scratch.git'\n",
            "            print('Đã nạp GitHub Access Token thành công từ Kaggle Secrets!')\n",
            "    except Exception as e:\n",
            "        print(f'Chạy ở chế độ public URL (không tìm thấy GH_TOKEN trong Secrets): {e}')\n",
            "\n",
            "    if not os.path.exists(os.path.join(WORKDIR, '.git')):\n",
            "        !git clone {repo_url} {WORKDIR}\n",
            "    else:\n",
            "        %cd {WORKDIR}\n",
            "        !git pull origin main\n",
            "\n",
            "    %cd {WORKDIR}\n",
            "    if WORKDIR not in sys.path:\n",
            "        sys.path.insert(0, WORKDIR)\n",
            "else:\n",
            "    # Chạy trên máy tính Local\n",
            "    if os.path.exists('llm-reasoning-from-scratch'):\n",
            "        if 'llm-reasoning-from-scratch' not in sys.path:\n",
            "            sys.path.insert(0, 'llm-reasoning-from-scratch')\n",
            "    elif '.' not in sys.path:\n",
            "        sys.path.insert(0, '.')\n",
            "\n",
            "# Import các parser và evaluators cốt lõi ngay tại môi trường gốc\n",
            "from src.evaluation.parser import GSM8KAnswerParser\n",
            "print('Working directory:', os.getcwd())\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 3: Dual-Track Base Model & Checkpoint Loading
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 3. Cấu hình Luồng Base Model & Nạp Checkpoint M2 (CoT SFT)\n",
            "Hỗ trợ 2 luồng thử nghiệm: `BASE_VARIANT = '500k'` hoặc `BASE_VARIANT = 'math'`.\n",
            "Chọn tập đánh giá: `EVAL_SPLIT = 'val'` (500 mẫu) hoặc `EVAL_SPLIT = 'test'` (1.319 mẫu official test).\n",
            "Khởi tạo `RUN_TAG = f'm2_{BASE_VARIANT}_{EVAL_SPLIT}'` để cô lập hoàn toàn kết quả, chống ghi đè.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import glob, os, shutil, hashlib, sys, json\n",
            "from datasets import load_dataset\n",
            "\n",
            "def compute_sha256(path):\n",
            "    h = hashlib.sha256()\n",
            "    with open(path, 'rb') as f:\n",
            "        while chunk := f.read(65536):\n",
            "            h.update(chunk)\n",
            "    return h.hexdigest()\n",
            "\n",
            "# ==============================================================================\n",
            "# 1. CẤU HÌNH THÍ NGHIỆM ĐỐI CHỨNG:\n",
            "# BASE_VARIANT: '500k' (TinyStories 500k) hoặc 'math' (Pretrained Math)\n",
            "# EVAL_SPLIT:   'val' (500 mẫu validation) hoặc 'test' (1,319 mẫu official test)\n",
            "# ==============================================================================\n",
            "BASE_VARIANT = 'math'  # <-- Chọn '500k' hoặc 'math'\n",
            "EVAL_SPLIT = 'val'     # <-- Chọn 'val' hoặc 'test'\n",
            "\n",
            "assert BASE_VARIANT in {'500k', 'math'}, f'BASE_VARIANT không hợp lệ: {BASE_VARIANT}'\n",
            "assert EVAL_SPLIT in {'val', 'test'}, f'EVAL_SPLIT không hợp lệ: {EVAL_SPLIT}'\n",
            "\n",
            "RUN_TAG = f'm2_{BASE_VARIANT}_{EVAL_SPLIT}'\n",
            "print(f'📌 ACTIVE RUN TAG: {RUN_TAG}')\n",
            "\n",
            "# 2. Tìm Checkpoint M2 tương ứng cho BASE_VARIANT đã chọn (chống fallback chéo)\n",
            "m2_candidates = []\n",
            "if BASE_VARIANT == '500k':\n",
            "    m2_candidates = [\n",
            "        'checkpoints/sft_M2_checkpoints/best_sft_cot_m0_500k.pt',\n",
            "        'checkpoints/sft_cot_m0_500k/best_sft_cot_m0_500k.pt',\n",
            "        '/kaggle/input/datasets/stellatr/llm-reasoning-sft-checkpoints/checkpoints/sft_cot_m0_500k/best_sft_cot_m0_500k.pt',\n",
            "    ] + glob.glob('/kaggle/input/**/best_sft_cot_m0_500k*.pt', recursive=True) \\\n",
            "      + glob.glob('**/best_sft_cot_m0_500k*.pt', recursive=True)\n",
            "else:\n",
            "    m2_candidates = [\n",
            "        'checkpoints/sft_M2_checkpoints/best_sft_cot_m0_math.pt',\n",
            "        'checkpoints/sft_cot_m0_math/best_sft_cot_m0_math.pt',\n",
            "        '/kaggle/input/datasets/stellatr/llm-reasoning-sft-checkpoints/checkpoints/sft_cot_m0_math/best_sft_cot_m0_math.pt',\n",
            "    ] + glob.glob('/kaggle/input/**/best_sft_cot_m0_math*.pt', recursive=True) \\\n",
            "      + glob.glob('**/best_sft_cot_m0_math*.pt', recursive=True)\n",
            "\n",
            "m2_ckpt = next((p for p in m2_candidates if os.path.isfile(p)), None)\n",
            "if m2_ckpt is None:\n",
            "    raise FileNotFoundError(\n",
            "        f\"❌ Không tìm thấy checkpoint M2 cho biến thể BASE_VARIANT='{BASE_VARIANT}'! \"\n",
            "        f\"Hệ thống từ chối fallback sang biến thể khác để bảo đảm tính toàn vẹn khoa học.\"\n",
            "    )\n",
            "\n",
            "size_mb = os.path.getsize(m2_ckpt) / (1024 * 1024)\n",
            "print(f'🎯 Target Evaluated Model ({BASE_VARIANT}): {m2_ckpt} ({size_mb:.1f} MB)')\n",
            "print(f'🔒 Checkpoint SHA-256: {compute_sha256(m2_ckpt)}')\n",
            "\n",
            "# 3. Tokenizer (Đồng bộ vào artifacts/tokenizer an toàn, chống SameFileError)\n",
            "tok_target = 'artifacts/tokenizer'\n",
            "os.makedirs(tok_target, exist_ok=True)\n",
            "target_vocab = os.path.join(tok_target, 'vocab.json')\n",
            "\n",
            "if not os.path.exists(target_vocab):\n",
            "    src_tok = None\n",
            "    possible_dirs = [\n",
            "        'artifacts/tokenizer',\n",
            "        os.path.join(m2_ckpt.split('/checkpoints/')[0], 'artifacts/tokenizer') if '/checkpoints/' in m2_ckpt else '',\n",
            "    ] + glob.glob('/kaggle/input/**/tokenizer', recursive=True)\n",
            "    \n",
            "    for d in possible_dirs:\n",
            "        if d and os.path.isdir(d) and os.path.exists(os.path.join(d, 'vocab.json')):\n",
            "            if os.path.abspath(d) != os.path.abspath(tok_target):\n",
            "                src_tok = d\n",
            "                break\n",
            "\n",
            "    if src_tok and os.path.abspath(src_tok) != os.path.abspath(tok_target):\n",
            "        for item in os.listdir(src_tok):\n",
            "            s_f = os.path.join(src_tok, item)\n",
            "            d_f = os.path.join(tok_target, item)\n",
            "            if not os.path.exists(d_f):\n",
            "                shutil.copy(s_f, d_f)\n",
            "    else:\n",
            "        vocabs = glob.glob('/kaggle/input/**/vocab.json', recursive=True)\n",
            "        for v in vocabs:\n",
            "            d = os.path.dirname(v)\n",
            "            if os.path.abspath(d) != os.path.abspath(tok_target):\n",
            "                for item in os.listdir(d):\n",
            "                    s_f = os.path.join(d, item)\n",
            "                    d_f = os.path.join(tok_target, item)\n",
            "                    if not os.path.exists(d_f):\n",
            "                        shutil.copy(s_f, d_f)\n",
            "                break\n",
            "\n",
            "assert os.path.exists(target_vocab), f'❌ Không tìm thấy tokenizer hợp lệ tại {tok_target}'\n",
            "print('✅ Tokenizer sẵn sàng tại:', tok_target)\n",
            "\n",
            "# 4. Dữ liệu GSM8K (Nạp Validation 500 mẫu hoặc Test 1,319 mẫu đúng chuẩn khoa học)\n",
            "val_file = 'data/processed/cot_sft_val.jsonl'\n",
            "test_file = 'data/processed/gsm8k_test.jsonl'\n",
            "eval_samples = []\n",
            "\n",
            "if EVAL_SPLIT == 'val':\n",
            "    if os.path.exists(val_file):\n",
            "        with open(val_file, 'r', encoding='utf-8') as f:\n",
            "            eval_samples = [json.loads(line) for line in f if line.strip()]\n",
            "    else:\n",
            "        print('Đang tải GSM8K validation split từ HuggingFace (seed 42)...')\n",
            "        raw = load_dataset('openai/gsm8k', 'main', split='train')\n",
            "        sp = raw.train_test_split(test_size=500, seed=42, shuffle=True)\n",
            "        eval_samples = [{'question': ex['question'], 'answer': ex['answer']} for ex in sp['test']]\n",
            "    assert len(eval_samples) == 500, f'Validation split phải có đúng 500 câu (hiện có: {len(eval_samples)})'\n",
            "elif EVAL_SPLIT == 'test':\n",
            "    if os.path.exists(test_file):\n",
            "        with open(test_file, 'r', encoding='utf-8') as f:\n",
            "            eval_samples = [json.loads(line) for line in f if line.strip()]\n",
            "    else:\n",
            "        print('Đang tải GSM8K official test split từ HuggingFace (1,319 mẫu)...')\n",
            "        raw_test = load_dataset('openai/gsm8k', 'main', split='test')\n",
            "        eval_samples = [{'question': ex['question'], 'answer': ex['answer']} for ex in raw_test]\n",
            "    if len(eval_samples) != 1319:\n",
            "        print(f'⚠️ Chú ý: Số lượng mẫu test là {len(eval_samples)} (chuẩn GSM8K test: 1,319)')\n",
            "\n",
            "if not eval_samples:\n",
            "    raise FileNotFoundError(f'Không thể nạp dữ liệu cho EVAL_SPLIT={EVAL_SPLIT}')\n",
            "\n",
            "print(f'📊 GSM8K Evaluation Split [{EVAL_SPLIT.upper()}]: {len(eval_samples)} questions ready.')\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 4: TensorBoard & Non-Blocking Localtunnel Setup
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 4. Mở Đường Hầm Xem Trực Tiếp TensorBoard từ xa (Localtunnel Safe Thread)\n",
            "Sử dụng kỹ thuật luồng Non-blocking an toàn tuyệt đối từ Notebook 05 để tránh treo kernel.\n",
            "Khởi tạo `SummaryWriter` với đường dẫn riêng biệt theo `RUN_TAG` để không bị trộn lẫn curves.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os, subprocess, time, urllib.request, threading, queue\n",
            "from torch.utils.tensorboard import SummaryWriter\n",
            "\n",
            "log_dir = f'/kaggle/working/llm-reasoning-from-scratch/logs/tts_{RUN_TAG}' if os.path.exists('/kaggle/working') else f'logs/tts_{RUN_TAG}'\n",
            "os.makedirs(log_dir, exist_ok=True)\n",
            "\n",
            "# 1. Khởi tạo SummaryWriter ghi curves độc lập cho phiên chạy này\n",
            "writer = SummaryWriter(log_dir=log_dir)\n",
            "print(f'📈 TensorBoard SummaryWriter initialized at: {log_dir}')\n",
            "\n",
            "# 2. Khởi chạy TensorBoard server ngầm trên cổng 6006\n",
            "try:\n",
            "    tb_proc = subprocess.Popen(\n",
            "        ['tensorboard', '--logdir', log_dir, '--host', '0.0.0.0', '--port', '6006'],\n",
            "        stdout=subprocess.DEVNULL,\n",
            "        stderr=subprocess.DEVNULL,\n",
            "    )\n",
            "except Exception as e:\n",
            "    print(f'Notice on tensorboard process: {e}')\n",
            "\n",
            "# 3. Lấy Tunnel Password (Public IP máy ảo Kaggle)\n",
            "tunnel_pwd = ''\n",
            "try:\n",
            "    tunnel_pwd = urllib.request.urlopen('https://loca.lt/mytunnelpassword', timeout=5).read().decode('utf8').strip()\n",
            "except Exception:\n",
            "    try:\n",
            "        tunnel_pwd = urllib.request.urlopen('https://api.ipify.org', timeout=5).read().decode('utf8').strip()\n",
            "    except Exception:\n",
            "        tunnel_pwd = 'Xem tại https://loca.lt/mytunnelpassword'\n",
            "\n",
            "# 4. Khởi chạy Localtunnel với cơ chế Non-Blocking Thread & Timeout an toàn\n",
            "tunnel_url = None\n",
            "try:\n",
            "    lt_proc = subprocess.Popen(\n",
            "        ['npx', '-y', 'localtunnel', '--port', '6006'],\n",
            "        stdout=subprocess.PIPE,\n",
            "        stderr=subprocess.STDOUT,\n",
            "        text=True,\n",
            "    )\n",
            "    \n",
            "    def enqueue_output(out, q):\n",
            "        for line in iter(out.readline, ''):\n",
            "            q.put(line)\n",
            "        out.close()\n",
            "        \n",
            "    out_q = queue.Queue()\n",
            "    t = threading.Thread(target=enqueue_output, args=(lt_proc.stdout, out_q))\n",
            "    t.daemon = True\n",
            "    t.start()\n",
            "    \n",
            "    start_wait = time.time()\n",
            "    while time.time() - start_wait < 15.0:\n",
            "        try:\n",
            "            line = out_q.get_nowait()\n",
            "            if 'your url is' in line.lower():\n",
            "                tunnel_url = line.split('is:')[-1].strip()\n",
            "                break\n",
            "        except queue.Empty:\n",
            "            time.sleep(0.5)\n",
            "except Exception as e:\n",
            "    print(f'Không thể khởi tạo tunnel: {e}')\n",
            "\n",
            "print('=' * 65)\n",
            "print(f'🔗 TENSORBOARD LIVE URL: {tunnel_url}')\n",
            "print(f'🔑 MẬT KHẨU (TUNNEL PASSWORD): {tunnel_pwd}')\n",
            "print('=' * 65)\n",
            "print('💡 HƯỚNG DẪN XEM KHI ĐANG SAVE VERSION HOẶC CHẠY TEST-TIME SCALING:')\n",
            "print('1. Bấm vào link TENSORBOARD LIVE URL ở trên.')\n",
            "print('2. Dán mã MẬT KHẨU vào ô \"Tunnel Password\" rồi bấm Submit.')\n",
            "print('3. Biểu đồ Accuracy vs K, Pass@k, Latency sẽ tự động cập nhật trực tiếp theo thời gian thực!')\n",
            "print('=' * 65)\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 5: Model & Inference Engine Initialization
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5. Khởi tạo Mô hình TransformerLM & Cỗ máy Suy luận (Inference Engine)\n",
            "Nạp trọng số checkpoint đã huấn luyện từ Giai đoạn 5 vào kiến trúc Decoder-only Transformer.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.model.transformer import TransformerLM\n",
            "from src.tokenizer.bpe import ByteLevelBPETokenizer\n",
            "from src.inference.engine import InferenceEngine\n",
            "from src.evaluation.parser import GSM8KAnswerParser\n",
            "\n",
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
            "tokenizer = ByteLevelBPETokenizer.load('artifacts/tokenizer')\n",
            "\n",
            "print(f'Loading model checkpoint: {m2_ckpt}')\n",
            "checkpoint = torch.load(m2_ckpt, map_location='cpu')\n",
            "cfg = checkpoint.get('config', {}).get('model', {})\n",
            "\n",
            "model = TransformerLM(\n",
            "    vocab_size=cfg.get('vocab_size', 8192),\n",
            "    d_model=cfg.get('d_model', 384),\n",
            "    n_layers=cfg.get('n_layers', 6),\n",
            "    n_heads=cfg.get('n_heads', 6),\n",
            "    head_dim=cfg.get('head_dim', 64),\n",
            "    intermediate_size=cfg.get('intermediate_size', 1024),\n",
            "    max_seq_len=cfg.get('max_seq_len', 2304),\n",
            "    weight_tying=True,\n",
            ").to(device)\n",
            "\n",
            "state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint\n",
            "model.load_state_dict(state_dict)\n",
            "model.eval()\n",
            "\n",
            "engine = InferenceEngine(model=model, tokenizer=tokenizer, device=device)\n",
            "print(f'✅ Model M2 ({BASE_VARIANT}) and Inference Engine successfully initialized on {device}!')\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 6: Smoke Test
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 6. Chạy Thử nghiệm Tiền Kiểm Tra (Pre-flight Smoke Test trên 3 mẫu)\n",
            "Kiểm tra nhanh cả 3 chiến lược: Greedy, Majority Voting và Best-of-N trên 3 câu hỏi đầu tiên.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.evaluation.test_time_scaling import TestTimeScalingEvaluator\n",
            "\n",
            "smoke_evaluator = TestTimeScalingEvaluator(\n",
            "    engine=engine,\n",
            "    tokenizer=tokenizer,\n",
            "    k_values=[1, 3],\n",
            "    candidate_seeds=[42, 43, 44],\n",
            ")\n",
            "\n",
            "print('🧪 Running Pre-flight Smoke Test on 3 samples...')\n",
            "smoke_samples = eval_samples[:3]\n",
            "smoke_result = smoke_evaluator.evaluate_all(smoke_samples, max_new_tokens=128, verbose=True)\n",
            "smoke_result.print_comparison_table()\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 7: Full Test-Time Scaling Benchmark Execution with Real-Time Logging
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 7. Thực thi Toàn diện Benchmark Test-Time Scaling ($K \\in \\{1, 3, 5\\}$)\n",
            "Sinh candidate pool ($K_{\\max} = 5$) với `temperature=0.8`, `top_p=0.95`, và seeds `[42, 43, 44, 45, 46]`.\n",
            "Cập nhật kết quả định kỳ lên TensorBoard theo thời gian thực mỗi 10 câu hỏi.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.evaluation.test_time_scaling import TestTimeScalingEvaluator\n",
            "\n",
            "# Cấu hình benchmark chuẩn hóa theo Master Plan §1.4.6\n",
            "K_VALUES = [1, 3, 5]  # Các mức ngân sách test-time compute\n",
            "CANDIDATE_SEEDS = [42, 43, 44, 45, 46]\n",
            "MAX_EVAL_SAMPLES = None  # Đặt số lượng mẫu muốn đánh giá (ví dụ: 100 hoặc None để chạy toàn bộ)\n",
            "\n",
            "evaluator = TestTimeScalingEvaluator(\n",
            "    engine=engine,\n",
            "    tokenizer=tokenizer,\n",
            "    k_values=K_VALUES,\n",
            "    candidate_seeds=CANDIDATE_SEEDS,\n",
            "    combined_weights=(0.2, 0.4, 0.4),  # w_format=0.2, w_arith=0.4, w_consist=0.4\n",
            ")\n",
            "\n",
            "target_samples = eval_samples[:MAX_EVAL_SAMPLES] if MAX_EVAL_SAMPLES is not None else eval_samples\n",
            "print(f'🚀 Starting Full Test-Time Scaling Benchmark on {len(target_samples)} samples...')\n",
            "print(f'Run Tag: {RUN_TAG} | Target Model: M2 ({BASE_VARIANT}) | Budget K: {K_VALUES} | Seeds: {CANDIDATE_SEEDS}')\n",
            "\n",
            "result = evaluator.evaluate_all(\n",
            "    samples=target_samples,\n",
            "    max_samples=MAX_EVAL_SAMPLES,\n",
            "    max_new_tokens=256,\n",
            "    sampling_temperature=0.8,\n",
            "    sampling_top_p=0.95,\n",
            "    use_cache=True,\n",
            "    verbose=True,\n",
            "    log_writer=writer,\n",
            "    log_interval=10,\n",
            "    tb_prefix=f'TTS_{RUN_TAG}_live',\n",
            ")\n",
            "\n",
            "# In bảng kết quả so sánh khoa học đối chuẩn\n",
            "result.print_comparison_table()\n",
            "\n",
            "# Ghi chốt đường cong đầy đủ cuối cùng vào TensorBoard\n",
            "result.log_to_tensorboard(writer=writer, global_step=0, prefix=f'TTS_{RUN_TAG}_final')\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 8: Visualization Plots
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 8. Trực quan hóa Khoa học: Đường cong Test-Time Scaling & Đánh đổi Compute\n",
            "Vẽ 2 biểu đồ quan trọng nhất của Hướng C:\n",
            "1. **Scaling Curves:** Observed Pass@k vs Majority Voting vs Best-of-N qua các mức $K=1, 3, 5$.\n",
            "2. **Pareto Frontier:** Độ chính xác (Accuracy) theo Chi phí Tính toán (Tokens & Latency).\n",
            "Biểu đồ được lưu độc lập theo `RUN_TAG` để không bị đè giữa các thí nghiệm.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import matplotlib.pyplot as plt\n",
            "import numpy as np\n",
            "\n",
            "os.makedirs('results/figures', exist_ok=True)\n",
            "k_vals = result.k_values\n",
            "\n",
            "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n",
            "\n",
            "# -------------------------------------------------------------\n",
            "# Plot 1: Test-Time Scaling Across Candidate Budgets K\n",
            "# -------------------------------------------------------------\n",
            "ax1 = axes[0]\n",
            "greedy_acc = result.greedy_flexible_acc * 100\n",
            "ax1.axhline(greedy_acc, color='gray', linestyle='--', linewidth=1.5, label=f'Greedy Baseline ({greedy_acc:.1f}%)')\n",
            "\n",
            "pass_k_curve = [result.pass_at_k.get(k, 0.0) * 100 for k in k_vals]\n",
            "voting_curve = [result.voting_flexible_acc.get(k, 0.0) * 100 for k in k_vals]\n",
            "bon_fmt_curve = [result.best_of_n_format_acc.get(k, 0.0) * 100 for k in k_vals]\n",
            "bon_arith_curve = [result.best_of_n_arithmetic_acc.get(k, 0.0) * 100 for k in k_vals]\n",
            "bon_comb_curve = [result.best_of_n_combined_acc.get(k, 0.0) * 100 for k in k_vals]\n",
            "\n",
            "ax1.plot(k_vals, pass_k_curve, 'o-', color='purple', linewidth=2.2, label='Observed Pass@k (Pool Bound)')\n",
            "ax1.plot(k_vals, voting_curve, 's-', color='tab:blue', linewidth=2.0, label='Majority Voting (Flex)')\n",
            "ax1.plot(k_vals, bon_fmt_curve, '^--', color='tab:orange', linewidth=1.8, label='Best-of-N (Format)')\n",
            "ax1.plot(k_vals, bon_arith_curve, 'd--', color='tab:green', linewidth=1.8, label='Best-of-N (Arithmetic)')\n",
            "ax1.plot(k_vals, bon_comb_curve, '*-', color='tab:red', linewidth=2.2, label='Best-of-N (Combined)')\n",
            "\n",
            "ax1.set_title(f'Test-Time Scaling Curves ({RUN_TAG.upper()})', fontsize=13, fontweight='bold')\n",
            "ax1.set_xlabel('Test-Time Candidate Budget (K / N)', fontsize=11)\n",
            "ax1.set_ylabel('Flexible Exact Match Accuracy (%)', fontsize=11)\n",
            "ax1.set_xticks(k_vals)\n",
            "ax1.grid(True, alpha=0.3)\n",
            "ax1.legend(loc='lower right', frameon=True)\n",
            "\n",
            "# -------------------------------------------------------------\n",
            "# Plot 2: Accuracy vs Cumulative Generated Tokens (Compute Tradeoff)\n",
            "# -------------------------------------------------------------\n",
            "ax2 = axes[1]\n",
            "tokens_curve = [result.avg_tokens_by_k.get(k, 0.0) for k in k_vals]\n",
            "\n",
            "ax2.scatter([result.greedy_avg_tokens], [greedy_acc], color='gray', s=120, zorder=5, label='Greedy Baseline')\n",
            "ax2.annotate('Greedy', (result.greedy_avg_tokens, greedy_acc), textcoords='offset points', xytext=(5,5))\n",
            "\n",
            "ax2.plot(tokens_curve, voting_curve, 's-', color='tab:blue', linewidth=2.0, label='Majority Voting')\n",
            "ax2.plot(tokens_curve, bon_comb_curve, '*-', color='tab:red', linewidth=2.2, label='Best-of-N (Combined)')\n",
            "ax2.plot(tokens_curve, pass_k_curve, 'o:', color='purple', linewidth=1.8, label='Pass@k Bound')\n",
            "\n",
            "for i, k in enumerate(k_vals):\n",
            "    ax2.annotate(f'K={k}', (tokens_curve[i], voting_curve[i]), textcoords='offset points', xytext=(-10,8), fontsize=9)\n",
            "\n",
            "ax2.set_title(f'Compute-Accuracy Tradeoff ({RUN_TAG.upper()})', fontsize=13, fontweight='bold')\n",
            "ax2.set_xlabel('Average Cumulative Generated Tokens per Question', fontsize=11)\n",
            "ax2.set_ylabel('Flexible Exact Match Accuracy (%)', fontsize=11)\n",
            "ax2.grid(True, alpha=0.3)\n",
            "ax2.legend(loc='lower right', frameon=True)\n",
            "\n",
            "plt.tight_layout()\n",
            "fig_path = f'results/figures/tts_scaling_{RUN_TAG}.png'\n",
            "plt.savefig(fig_path, dpi=300)\n",
            "plt.show()\n",
            "print(f'✅ Figure saved to: {fig_path}')\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 9: Qualitative Error Analysis & Traces
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 9. Phân Tích Lời Giải Thực Tế (Qualitative Error & Trace Analysis)\n",
            "Kiểm tra 3 trường hợp điển hình:\n",
            "1. Trường hợp Majority Voting hoặc Verifier sửa sai thành công cho Greedy.\n",
            "2. Trường hợp Verifier Arithmetic bắt được ảo giác số học.\n",
            "3. Thất bại chung của toàn bộ Candidate Pool (Pass@k = 0).\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.evaluation.parser import GSM8KAnswerParser\n",
            "\n",
            "print('=' * 80)\n",
            "print(f'🔍 PHÂN TÍCH CHUYÊN SÂU LỜI GIẢI MẪU ({RUN_TAG.upper()})')\n",
            "print('=' * 80)\n",
            "\n",
            "corrected_cases = []\n",
            "for pool in result.pools:\n",
            "    g_correct = pool.greedy_candidate and pool.greedy_candidate.is_valid_answer and \\\n",
            "                GSM8KAnswerParser.is_exact_match(pool.greedy_candidate.normalized_answer, pool.ground_truth, strict=False)\n",
            "    v5_res = pool.majority_vote(5, strict=False)\n",
            "    if not g_correct and v5_res.is_correct:\n",
            "        corrected_cases.append(pool)\n",
            "\n",
            "print(f'Số lượng câu hỏi Greedy SAI nhưng Majority Voting K=5 ĐÃ SỬA ĐÚNG: {len(corrected_cases)}')\n",
            "if corrected_cases:\n",
            "    sample_pool = corrected_cases[0]\n",
            "    print('\\n--- [VÍ DỤ THÀNH CÔNG: VOTING SỬA SAI CHO GREEDY] ---')\n",
            "    print(f'Question: {sample_pool.question}')\n",
            "    print(f'Ground Truth: {sample_pool.ground_truth}')\n",
            "    print(f'Greedy Output: {sample_pool.greedy_candidate.raw_text}')\n",
            "    print(f'Greedy Answer: {sample_pool.greedy_candidate.normalized_answer} (WRONG)')\n",
            "    v_res = sample_pool.majority_vote(5, strict=False)\n",
            "    print(f'Voting K=5 Selected Answer: {v_res.selected_answer} (CORRECT!)')\n",
            "    print(f'Vote Distribution: {v_res.vote_counts}')\n",
            "else:\n",
            "    print('Hiển thị câu hỏi đầu tiên trong pool để khảo sát:')\n",
            "    p = result.pools[0]\n",
            "    print(f'Question: {p.question}')\n",
            "    print(f'Ground Truth: {p.ground_truth}')\n",
            "    print(f'Greedy: {p.greedy_candidate.raw_text[:120]}... | Ans: {p.greedy_candidate.normalized_answer}')\n",
            "    for idx, c in enumerate(p.candidates[:3]):\n",
            "        print(f'Cand #{idx} (Seed {c.seed}): Ans={c.normalized_answer} | Strict={c.strict_answer}')\n"
        ]
    })

    # -------------------------------------------------------------
    # Cell 10: Artifacts Export & Summary
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 10. Xuất Báo Cáo & Danh Mục Artifacts Giai Đoạn 6 (Milestone 3 Deliverables)\n",
            "Tổ chức thư mục artifacts riêng biệt theo cấu trúc đề xuất `results/{RUN_TAG}/`:\n",
            "- `metrics.csv`: Bảng số liệu chi tiết phân tách rõ ràng `match_mode` (strict và flexible).\n",
            "- `predictions.jsonl`: Lưu toàn bộ candidate traces và quyết định lựa chọn của từng chiến lược.\n",
            "- `run_config.json`: Metadata về checkpoint SHA-256, model config, seeds, và thời gian chạy.\n"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "run_dir = f'results/{RUN_TAG}'\n",
            "os.makedirs(run_dir, exist_ok=True)\n",
            "\n",
            "# File paths chính thức theo thư mục cô lập RUN_TAG\n",
            "csv_path = f'{run_dir}/metrics.csv'\n",
            "jsonl_path = f'{run_dir}/predictions.jsonl'\n",
            "config_path = f'{run_dir}/run_config.json'\n",
            "fig_path = f'results/figures/tts_scaling_{RUN_TAG}.png'\n",
            "\n",
            "# Xuất metrics và candidates\n",
            "result.export_csv(csv_path)\n",
            "result.export_jsonl(jsonl_path)\n",
            "\n",
            "# Lưu metadata cấu hình thí nghiệm phục vụ báo cáo khoa học\n",
            "run_config = {\n",
            "    'run_tag': RUN_TAG,\n",
            "    'base_variant': BASE_VARIANT,\n",
            "    'eval_split': EVAL_SPLIT,\n",
            "    'checkpoint_path': m2_ckpt,\n",
            "    'checkpoint_sha256': compute_sha256(m2_ckpt),\n",
            "    'k_values': K_VALUES,\n",
            "    'candidate_seeds': CANDIDATE_SEEDS,\n",
            "    'total_samples_evaluated': len(target_samples),\n",
            "    'greedy_flexible_acc': result.greedy_flexible_acc,\n",
            "    'greedy_strict_acc': result.greedy_strict_acc,\n",
            "    'majority_voting_k5_flex': result.voting_flexible_acc.get(5, 0.0),\n",
            "    'best_of_n_combined_n5': result.best_of_n_combined_acc.get(5, 0.0),\n",
            "    'observed_pass_at_5': result.pass_at_k.get(5, 0.0),\n",
            "}\n",
            "with open(config_path, 'w', encoding='utf-8') as f:\n",
            "    json.dump(run_config, f, indent=2, ensure_ascii=False)\n",
            "\n",
            "# Đồng thời lưu thêm bản sao phẳng ngoài results/ để tương thích ngược\n",
            "shutil.copy(csv_path, f'results/tts_metrics_{RUN_TAG}.csv')\n",
            "shutil.copy(jsonl_path, f'results/tts_predictions_{RUN_TAG}.jsonl')\n",
            "\n",
            "print('\\n' + '=' * 65)\n",
            "print(f'📁 DANH MỤC ARTIFACTS HOÀN THÀNH CHO [{RUN_TAG.upper()}]:')\n",
            "print(f'1. Run Directory:    {run_dir}/')\n",
            "print(f'2. Metrics CSV:      {csv_path}')\n",
            "print(f'3. Raw Traces JSONL: {jsonl_path}')\n",
            "print(f'4. Run Config JSON:  {config_path}')\n",
            "print(f'5. TensorBoard Logs: {log_dir}')\n",
            "print(f'6. Scaling Curves:   {fig_path}')\n",
            "print('=' * 65)\n",
            "\n",
            "# Liệt kê chi tiết dung lượng file\n",
            "!ls -lh {run_dir}/ results/figures/tts_scaling_{RUN_TAG}.png\n"
        ]
    })

    nb = {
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
        "nbformat_minor": 4
    }

    # Write 06-test-time-scaling.ipynb
    path1 = "llm-reasoning-from-scratch/notebooks/06-test-time-scaling.ipynb"
    with open(path1, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Generated {path1}")

    # Write 06_reasoning_evaluation.ipynb (identical content)
    path2 = "llm-reasoning-from-scratch/notebooks/06_reasoning_evaluation.ipynb"
    with open(path2, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Generated {path2}")

if __name__ == "__main__":
    create_notebook()
