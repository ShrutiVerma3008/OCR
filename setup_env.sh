#!/usr/bin/env bash
# =============================================================================
# setup_env.sh — Railway Document AI: Environment Setup
# =============================================================================
# Target  : Linux | 2× RTX 4500 Ada (24 GB) | CUDA 12.1 | Python 3.11
# Env     : Installs into existing 'ocr_pipeline' conda environment
# Usage   : bash setup_env.sh
# =============================================================================

set -euo pipefail

# ── Helpers ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; RESET='\033[0m'

info()  { echo -e "${CYAN}[INFO]${RESET}  $*"; }
ok()    { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
err()   { echo -e "${RED}[ERROR]${RESET} $*"; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="ocr_pipeline"
MODEL_DIR="${SCRIPT_DIR}/models"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  Railway Document AI — Environment Setup"
echo "════════════════════════════════════════════════════════"
echo ""

# ── 1. Locate conda ─────────────────────────────────────────────────────────
info "Locating conda..."

# Try multiple locations
CONDA_BIN=""
for candidate in \
    "$(command -v conda 2>/dev/null || true)" \
    "$HOME/miniconda3/bin/conda" \
    "$HOME/anaconda3/bin/conda" \
    "/opt/conda/bin/conda"; do
    if [[ -x "$candidate" ]]; then
        CONDA_BIN="$candidate"
        break
    fi
done

if [[ -z "$CONDA_BIN" ]]; then
    err "conda not found. Install Miniconda or Anaconda first."
    exit 1
fi

ok "conda found at ${CONDA_BIN}"

# Source conda shell functions
CONDA_BASE="$(dirname "$(dirname "$CONDA_BIN")")"
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
fi

# ── 2. Activate environment ─────────────────────────────────────────────────
info "Activating environment '${ENV_NAME}'..."

# Check if it exists in either miniconda3 or anaconda3
if conda info --envs 2>/dev/null | grep -q "$ENV_NAME"; then
    conda activate "$ENV_NAME"
    ok "Activated ${ENV_NAME}"
else
    warn "Environment '${ENV_NAME}' not found — creating it..."
    # Try with miniconda3 if available
    MINICONDA_CONDA="$HOME/miniconda3/bin/conda"
    if [[ -x "$MINICONDA_CONDA" ]]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda create -n "$ENV_NAME" python=3.11 -y
        conda activate "$ENV_NAME"
    else
        conda create -n "$ENV_NAME" python=3.11 -y
        conda activate "$ENV_NAME"
    fi
    ok "Created and activated ${ENV_NAME}"
fi

# ── 3. Check GPU ─────────────────────────────────────────────────────────────
info "Checking GPU..."
if command -v nvidia-smi &>/dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo 0)
    ok "Found ${GPU_COUNT} GPU(s):"
    echo "    ${GPU_INFO}"
else
    warn "nvidia-smi not found — GPU acceleration may not work"
fi

# ── 4. Install PaddlePaddle GPU (CUDA 11.8 index) ───────────────────────────
info "Installing PaddlePaddle GPU (CUDA 11.8)..."
pip install paddlepaddle-gpu==3.0.0 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu118/ \
    --default-timeout=300 2>&1 | tail -5
ok "PaddlePaddle GPU installed"

# ── 5. Install remaining pip packages ────────────────────────────────────────
info "Installing pip packages from requirements.txt..."
pip install -r "${SCRIPT_DIR}/requirements.txt" \
    --default-timeout=300 2>&1 | tail -10
ok "Pip packages installed"

# ── 6. Download PaddleOCR models ────────────────────────────────────────────
info "Downloading PaddleOCR models for offline use..."

mkdir -p "${MODEL_DIR}/paddleocr"

# Let PaddleOCR download models on first use by running a quick import
python3 -c "
from paddleocr import PaddleOCR
import os

print('  Downloading Hindi models...')
ocr_hi = PaddleOCR(lang='hi', use_gpu=False, show_log=False)
print('  Downloading English models...')
ocr_en = PaddleOCR(lang='en', use_gpu=False, show_log=False)
print('  Models cached successfully.')
" 2>&1 | grep -v "^$" | head -20

ok "PaddleOCR models cached"

# ── 7. Download DocLayout-YOLO weights ──────────────────────────────────────
info "Checking DocLayout-YOLO weights..."

DOCLAYOUT_DIR="${MODEL_DIR}/doclayout_yolo"
DOCLAYOUT_WEIGHTS="${DOCLAYOUT_DIR}/doclayout_yolo_docstructbench_imgsz1024.pt"
mkdir -p "${DOCLAYOUT_DIR}"

if [[ -f "$DOCLAYOUT_WEIGHTS" ]]; then
    ok "DocLayout-YOLO weights already present"
else
    info "Downloading DocLayout-YOLO weights..."
    python3 -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id='juliozhao/DocLayout-YOLO-DocStructBench',
    filename='doclayout_yolo_docstructbench_imgsz1024.pt',
    local_dir='${DOCLAYOUT_DIR}',
)
print(f'  Downloaded to: {path}')
" 2>&1 | tail -5
    if [[ -f "$DOCLAYOUT_WEIGHTS" ]]; then
        ok "DocLayout-YOLO weights downloaded"
    else
        warn "DocLayout-YOLO weights download may have failed — check manually"
    fi
fi

# ── 8. Verify Ollama ────────────────────────────────────────────────────────
info "Checking Ollama..."
if command -v ollama &>/dev/null; then
    OLLAMA_VERSION=$(ollama --version 2>/dev/null || echo "unknown")
    ok "Ollama: ${OLLAMA_VERSION}"

    # Check if model is available
    if ollama list 2>/dev/null | grep -q "qwen"; then
        ok "Qwen model found in Ollama"
    else
        warn "No Qwen model found. Pull one with: ollama pull qwen3.6:latest"
    fi
else
    warn "Ollama not found. Install from https://ollama.com"
fi

# ── 9. Verify installation ──────────────────────────────────────────────────
info "Running verification checks..."
echo ""

python3 -c "
import sys

checks = []

def check(name, fn):
    try:
        fn()
        print(f'  \033[32m✓\033[0m {name}')
        checks.append(True)
    except Exception as e:
        print(f'  \033[31m✗\033[0m {name}: {e}')
        checks.append(False)

# Core
check('PyMuPDF',      lambda: __import__('pymupdf'))
check('OpenCV',       lambda: __import__('cv2'))
check('NumPy',        lambda: __import__('numpy'))
check('Pillow',       lambda: __import__('PIL'))
check('PyYAML',       lambda: __import__('yaml'))
check('Pydantic',     lambda: __import__('pydantic'))
check('tqdm',         lambda: __import__('tqdm'))

# OCR
check('PaddlePaddle', lambda: __import__('paddle'))
check('PaddleOCR',    lambda: __import__('paddleocr'))

# Layout
check('DocLayout-YOLO', lambda: __import__('doclayout_yolo'))

# LLM
check('ollama (pip)',  lambda: __import__('ollama'))

# API
check('FastAPI',       lambda: __import__('fastapi'))
check('uvicorn',       lambda: __import__('uvicorn'))

# CUDA
import torch
cuda_ok = torch.cuda.is_available()
gpu_count = torch.cuda.device_count() if cuda_ok else 0
check(f'PyTorch CUDA ({gpu_count} GPU)',
      lambda: None if cuda_ok else (_ for _ in ()).throw(RuntimeError('No CUDA')))

try:
    import paddle
    paddle_cuda = paddle.device.is_compiled_with_cuda()
    check(f'Paddle CUDA',
          lambda: None if paddle_cuda else (_ for _ in ()).throw(RuntimeError('No CUDA')))
except:
    check('Paddle CUDA', lambda: (_ for _ in ()).throw(RuntimeError('Not available')))

passed = sum(checks)
total = len(checks)
print()
if passed == total:
    print(f'  \033[32m✓ All {total} checks passed\033[0m')
else:
    print(f'  \033[33m{passed}/{total} checks passed\033[0m')
"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  Setup complete!"
echo ""
echo "  Usage:"
echo "    conda activate ${ENV_NAME}"
echo "    cd ${SCRIPT_DIR}"
echo "    python run_pipeline.py --pdf ./input_pdfs/sample.pdf"
echo "════════════════════════════════════════════════════════"
