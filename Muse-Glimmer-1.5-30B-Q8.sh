#!/bin/bash
set -euo pipefail

# ============================================
# 1. ตรวจสอบ CUDA & เตรียม environment
# ============================================
echo "=== CUDA Version ==="
nvcc --version

export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc

# ============================================
# 2. Clone llama.cpp (latest)
# ============================================
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git
fi
cd llama.cpp

# ============================================
# 3. Build สำหรับ sm_89 (L40 / L40S)
# ============================================
cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DLLAMA_CURL=ON \
    -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release -j"$(nproc)"

# ตรวจสอบว่า build สำเร็จ
if [ ! -f "build/bin/llama-server" ]; then
    echo "❌ Build failed: llama-server not found"
    exit 1
fi

# ============================================
# 4. Download โมเดล Q8_0
# ============================================
MODEL_URL="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Q8_0.gguf"
MODEL_FILE="Muse-Glimmer-1.5-30B-Q8_0.gguf"

if [ ! -f "$MODEL_FILE" ]; then
    echo "=== Downloading Q8_0 model (≈29.6 GB) ==="
    wget -O "$MODEL_FILE" "$MODEL_URL"
fi

# ============================================
# 5. Start llama-server (Optimized for L40S)
# ============================================
echo "=== Starting llama-server ==="
./build/bin/llama-server \
    -m "$MODEL_FILE" \
    --host 0.0.0.0 \
    --port 8080 \
    --ctx-size 131072 \
    -ngl 99 \
    -fa 1 \
    -ctk q8_0 \
    -ctv q8_0 \
    -np 1 \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 64
