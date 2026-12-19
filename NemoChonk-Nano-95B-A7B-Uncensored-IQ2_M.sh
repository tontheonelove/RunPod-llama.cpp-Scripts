#!/bin/bash
# ============================================================
# RunPod llama.cpp Server — NemoChonk-Nano-95B-A7B-Uncensored (IQ2_M)
# Target GPU : NVIDIA L40 / L40S (sm_89, 48GB VRAM)
# Base Image : runpod/pytorch:2.2.0-cu1320-torch2130-ubuntu2404
# Repo       : https://github.com/ggml-org/llama.cpp (PR #35028)
# ============================================================
set -euo pipefail

# ---------- Model config ----------
MODEL_REPO="AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF"
QUANT_PATTERN="*IQ2_M*"   # 匹配 IQ2_M 变体

# ---------- Paths ----------
WORKSPACE="/workspace"
MODEL_DIR="${WORKSPACE}/models/nemochonk-nano-95b-iq2_m"
LLAMA_DIR="${WORKSPACE}/llama.cpp"

# ---------- Server config ----------
HOST="0.0.0.0"
PORT=8000
# ⚠️ 该 GGUF 构建仅支持最高 2048 tokens 的上下文，不可调大
CTX_SIZE=2048
N_GPU_LAYERS=99
BATCH_SIZE=2048
UBATCH_SIZE=512
THREADS=$(nproc --all)

# ============================================================
# [0/5] 检查 GPU
# ============================================================
echo "==> [0/5] 检查 GPU..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || {
  echo "❌ 未检测到 GPU"
  exit 1
}

# ============================================================
# [1/5] 安装依赖
# ============================================================
echo "==> [1/5] 安装依赖..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential cmake git wget curl python3-pip > /dev/null
pip install -q --upgrade huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

# ============================================================
# [2/5] 获取 llama.cpp (PR #35028 指定 commit)
# ============================================================
echo "==> [2/5] 获取 llama.cpp (PR #35028)..."
if [ ! -d "${LLAMA_DIR}" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi
cd "${LLAMA_DIR}"
# 拉取 PR 引用并切换到指定的 commit（该 commit 是经 AtomicChat 验证可用的版本）
git fetch origin refs/pull/35028/head
git checkout --detach 56489a569ded577e5420cedb839c47f0b338a17a
echo "    llama.cpp commit: $(git rev-parse --short HEAD)"

# ============================================================
# [3/5] 编译 llama.cpp (CUDA sm_89, 仅编译 llama-server)
# ============================================================
echo "==> [3/5] 编译 llama.cpp (CUDA sm_89)..."
cmake -S . -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLLAMA_CURL=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j"$(nproc)" --target llama-server

# ============================================================
# [4/5] 下载 IQ2_M 模型
# ============================================================
echo "==> [4/5] 下载模型 (IQ2_M)..."
mkdir -p "${MODEL_DIR}"

python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${MODEL_REPO}",
    allow_patterns=["${QUANT_PATTERN}"],
    local_dir="${MODEL_DIR}",
    max_workers=8,
)
print("✅ 下载完成")
PY

# 查找 IQ2_M 的 GGUF 文件（可能是 split 分片，自动取第一片）
MODEL_PATH=$(find "${MODEL_DIR}" -name "*IQ2_M*.gguf" | sort | head -n 1)
if [ -z "${MODEL_PATH}" ]; then
  echo "❌ 未找到 IQ2_M 的 GGUF 文件"
  echo "📂 目录内容："
  ls -lah "${MODEL_DIR}"
  exit 1
fi
echo "✅ 模型：${MODEL_PATH}"

# ============================================================
# [5/5] 启动 llama-server
# ============================================================
echo "==> [5/5] 启动 llama-server 于 ${HOST}:${PORT}..."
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
  --parallel 1 \
  --verbose
