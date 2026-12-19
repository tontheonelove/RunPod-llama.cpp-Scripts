#!/bin/bash
# ============================================================
# RunPod llama.cpp Server — Muse-Glimmer-1.5-30B-Uncensored (Q8_0)
# Target GPU : NVIDIA L40 / L40S (sm_89, 48GB VRAM)
# Base Image : runpod/pytorch:2.2.0-cu1320-torch2130-ubuntu2404
# Repo       : https://github.com/ggml-org/llama.cpp
# ⚠️ ต้องใช้ llama.cpp build b10353 หรือใหม่กว่า (รองรับ muse-glimmer)
# ============================================================
set -euo pipefail

# ---------- Model config ----------
MODEL_REPO="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
MODEL_FILE="Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf"   # ไฟล์เดียว 29.6 GB

# ---------- Paths ----------
WORKSPACE="/workspace"
MODEL_DIR="${WORKSPACE}/models/muse-glimmer-1.5-30b-uncensored-q8_0"
LLAMA_DIR="${WORKSPACE}/llama.cpp"

# ---------- Server config ----------
HOST="0.0.0.0"
PORT=8000
CTX_SIZE=65536          # L40 48GB: Q8_0 ~29.6GB + KV cache ~3.4GB @65K → ปลอดภัย
N_GPU_LAYERS=99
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
COMMIT=$(git rev-parse --short HEAD)
echo "    llama.cpp commit: ${COMMIT}"

# ⚠️ ตรวจสอบว่ารองรับ muse-glimmer (ต้อง >= b10353)
# ถ้า commit เก่าเกินไป ให้ pull ล่าสุดอีกครั้งหรือ clone ใหม่
if ! grep -rq "muse-glimmer" src/ 2>/dev/null; then
  echo "⚠️  ไม่พบการรองรับ muse-glimmer ใน source — กำลัง force update..."
  cd "${LLAMA_DIR}"
  git fetch --depth 1 origin master
  git reset --hard origin/master
  echo "    อัปเดตเป็น commit: $(git rev-parse --short HEAD)"
fi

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
# [4/5] ดาวน์โหลดโมเดล
# ============================================================
echo "==> [4/5] ดาวน์โหลดโมเดล (${MODEL_FILE})..."
mkdir -p "${MODEL_DIR}"

python3 - <<PY
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="${MODEL_REPO}",
    filename="${MODEL_FILE}",
    local_dir="${MODEL_DIR}",
)
print(f"✅ Download complete: {path}")
PY

MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"
if [ ! -f "${MODEL_PATH}" ]; then
  echo "❌ ไม่พบไฟล์โมเดล: ${MODEL_PATH}"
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
  --jinja \
  --flash-attn on \
  --metrics \
  --verbose
