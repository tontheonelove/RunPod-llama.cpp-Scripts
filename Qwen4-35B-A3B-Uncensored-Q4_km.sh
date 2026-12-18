#!/bin/bash
# ============================================================
# RunPod llama.cpp Server — Qwen4-35B-A3B-Uncensored (AD-Q4_K_M)
# Target GPU : NVIDIA L40 / L40S (sm_89, 48GB VRAM)
# Base Image : runpod/pytorch:2.2.0-cu1320-torch2130-ubuntu2404
# Repo       : https://github.com/ggml-org/llama.cpp
# ============================================================
set -euo pipefail

# ---------- Model config ----------
MODEL_REPO="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
MODEL_PREFIX="Qwen4-35B-A3B-Uncensored-AD-Q4_K_M"   # ใช้เป็น prefix ของไฟล์ GGUF

# ---------- Paths ----------
WORKSPACE="/workspace"
MODEL_DIR="${WORKSPACE}/models/qwen4-35b-a3b-uncensored-ad-q4_k_m"
LLAMA_DIR="${WORKSPACE}/llama.cpp"

# ---------- Server config (ปรับได้ตามต้องการ) ----------
HOST="0.0.0.0"
PORT=8000
CTX_SIZE=65536          # เพิ่มเป็น 65536 / 131072 ได้ถ้า VRAM เหลือ
N_GPU_LAYERS=99         # offload ทั้งหมดลง GPU
BATCH_SIZE=2048
UBATCH_SIZE=512
THREADS=$(nproc --all)

# ============================================================
# [0/5] ตรวจสอบ GPU
# ============================================================
echo "==> [0/5] ตรวจสอบ GPU..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || {
  echo "❌ ไม่พบ GPU — กรุณาตรวจสอบว่า RunPod เปิด GPU ไว้"
  exit 1
}

# ============================================================
# [1/5] ติดตั้ง dependencies
# ============================================================
echo "==> [1/5] ติดตั้ง dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential cmake git wget curl python3-pip > /dev/null

# ติดตั้ง huggingface_hub + hf_transfer (accelerated download)
pip install -q --upgrade huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

# ============================================================
# [2/5] Clone / Update llama.cpp
# ============================================================
echo "==> [2/5] Clone / Update llama.cpp..."
if [ ! -d "${LLAMA_DIR}" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
else
  cd "${LLAMA_DIR}" && git pull --ff-only
fi
cd "${LLAMA_DIR}"
echo "    llama.cpp commit: $(git rev-parse --short HEAD)"

# ============================================================
# [3/5] Build llama.cpp (CUDA sm_89)
# ============================================================
echo "==> [3/5] Build llama.cpp (CUDA sm_89)..."
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLLAMA_CURL=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release -j"$(nproc)" \
  --target llama-server llama-cli

# ============================================================
# [4/5] ดาวน์โหลดโมเดล (ใช้ Python API — ไม่พึ่งชื่อ CLI)
# ============================================================
echo "==> [4/5] ดาวน์โหลดโมเดล (${MODEL_PREFIX})..."
mkdir -p "${MODEL_DIR}"

python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${MODEL_REPO}",
    allow_patterns=["${MODEL_PREFIX}*.gguf"],
    local_dir="${MODEL_DIR}",
    max_workers=8,
)
print("✅ Download complete")
PY

# หา split แรก — pattern ยืดหยุ่นรองรับจำนวน split ใดๆ
MODEL_PATH=$(find "${MODEL_DIR}" -name "${MODEL_PREFIX}-00001-of-*.gguf" | head -n 1)
if [ -z "${MODEL_PATH}" ]; then
  echo "❌ ไม่พบไฟล์โมเดล split แรก"
  echo "📂 ไฟล์ที่พบใน ${MODEL_DIR}:"
  ls -lah "${MODEL_DIR}" || true
  exit 1
fi
echo "✅ Model: ${MODEL_PATH}"

# ============================================================
# [5/5] เริ่ม llama-server
# ============================================================
echo "==> [5/5] เริ่ม llama-server บน ${HOST}:${PORT}..."
exec "${LLAMA_DIR}/build/bin/llama-server" \
  --model "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --ctx-size "${CTX_SIZE}" \
  --n-gpu-layers "${N_GPU_LAYERS}" \
  --batch-size "${BATCH_SIZE}" \
  --ubatch-size "${UBATCH_SIZE}" \
  --threads "${THREADS}" \
  --metrics \
  --verbose
