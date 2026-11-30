#!/usr/bin/env bash
#===============================================================================
# 🚀 RunPod + llama.cpp v1.1.0 | Qwen3.8-27B TURBO (TBrill) Q8_0 | GPU L40
# Image: runpod/pytorch:2.2.0-cu1320-torch2130-ubuntu2404
#
# วิธีใช้:  bash run_qwen38.sh [start|stop|restart|status|logs|bench]
#
# Env overrides (ตัวอย่าง):
#   CTX_SIZE=65536 API_KEY=mysecret bash run_qwen38.sh
#   SPEC_MTP=0 bash run_qwen38.sh        # ปิด MTP speculative decoding
#
# Idempotent: รันซ้ำได้ — build/model ที่ครบแล้วจะถูกข้ามอัตโนมัติ
#===============================================================================
set -euo pipefail

#--------------------------- CONFIG -------------------------------------------
LLAMA_TAG="${LLAMA_TAG:-v1.1.0}"          # pin เวอร์ชันล่าสุด (26 พ.ย. 2026)
MODEL_REPO="DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF"
MODEL_FILE="Qwen3.8-27B-TBrill-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q8_0.gguf"
MODEL_BYTES=29047324160                   # ขนาดจริงจาก HF API (ใช้ตรวจไฟล์ครบ)

WORK=/workspace                           # volume ถาวรของ RunPod (restart ไม่หาย)
SRC_DIR="$WORK/llama.cpp"
BUILD_DIR="$SRC_DIR/build"
BIN_DIR="$BUILD_DIR/bin"
MODEL_DIR="$WORK/models"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
LOG_DIR="$WORK/logs"
LOG_FILE="$LOG_DIR/llama-server.log"
PID_FILE="$WORK/llama-server.pid"
STAMP_FILE="$BUILD_DIR/.build_stamp"

PORT="${PORT:-8080}"                      # พอร์ต chat/API ตามโจทย์
CTX_SIZE="${CTX_SIZE:-32768}"             # 32K ต่อ slot (เพิ่มได้ ดูหมายเหตุท้ายสคริปต์)
PARALLEL="${PARALLEL:-1}"                 # จำนวน slot พร้อมกัน (chat ส่วนตัว = 1)
KV_TYPE="${KV_TYPE:-q8_0}"                # KV cache 8-bit (มี FA kernel compile ให้ default)
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-1024}"                  # ubatch ใหญ่ = prefill เร็วขึ้นบน L40
NGL="${NGL:-999}"                         # offload ทุก layer ขึ้น GPU
API_KEY="${API_KEY:-}"                    # แนะนำให้ตั้ง! (proxy เปิด public)
HF_TOKEN="${HF_TOKEN:-}"                  # repo นี้ public — ไม่จำเป็น
SPEC_MTP="${SPEC_MTP:-1}"                 # 1 = เปิด MTP speculative (มี auto-fallback)
SPEC_N_MAX="${SPEC_N_MAX:-3}"
ALIAS="qwen3.8-27b-turbo-q8"

export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=1        # ดาวน์โหลดแบบ multi-connection
export HF_XET_HIGH_PERFORMANCE=1          # repo นี้เป็น Xet storage → โหลดเร็วสุด

#--------------------------- HELPERS ------------------------------------------
log(){ printf '\n\033[1;36m[%s]\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
die(){ printf '\n\033[1;31m❌ %s\033[0m\n' "$*" >&2; exit 1; }
file_bytes(){ stat -c%s "$1" 2>/dev/null || echo 0; }
server_pid(){ if [[ -f "$PID_FILE" ]]; then cat "$PID_FILE"; fi; }
server_alive(){ local p; p="$(server_pid)"; [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; }
health_code(){ curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$PORT/health" || true; }

stop_server(){
  local p; p="$(server_pid)"
  if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
    log "Stopping server (PID $p)..."
    kill "$p" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$p" 2>/dev/null; then break; fi
      sleep 1
    done
    if kill -0 "$p" 2>/dev/null; then kill -9 "$p" 2>/dev/null || true; fi
  fi
  rm -f "$PID_FILE"
}

#--------------------------- 1) DEPENDENCIES ----------------------------------
install_deps(){
  local need=()
  command -v git     >/dev/null 2>&1 || need+=(git)
  command -v cmake   >/dev/null 2>&1 || need+=(cmake)
  command -v ninja   >/dev/null 2>&1 || need+=(ninja-build)
  command -v gcc     >/dev/null 2>&1 || need+=(gcc)
  command -v g++     >/dev/null 2>&1 || need+=(g++)
  command -v curl    >/dev/null 2>&1 || need+=(curl)
  command -v python3 >/dev/null 2>&1 || need+=(python3)
  dpkg -s libcurl4-openssl-dev >/dev/null 2>&1 || need+=(libcurl4-openssl-dev)
  dpkg -s ca-certificates      >/dev/null 2>&1 || need+=(ca-certificates)
  if (( ${#need[@]} > 0 )); then
    log "Installing packages: ${need[*]}"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "${need[@]}"
  fi
  if ! python3 -m pip --version >/dev/null 2>&1; then
    apt-get install -y -qq --no-install-recommends python3-pip
  fi
  # ติดตั้งเฉพาะเมื่อยังไม่มี hf CLI (รันซ้ำจะได้ไม่เสียเวลา)
  if ! command -v hf >/dev/null 2>&1 && ! command -v huggingface-cli >/dev/null 2>&1; then
    log "Installing huggingface_hub (hf CLI + hf_transfer + hf_xet)"
    python3 -m pip install -q --upgrade "huggingface_hub[hf_transfer,hf_xet]" \
      || python3 -m pip install -q --upgrade --break-system-packages "huggingface_hub[hf_transfer,hf_xet]"
  fi
}

#--------------------------- 2) BUILD llama.cpp -------------------------------
build_llama(){
  local arch="$1" stamp="$LLAMA_TAG-sm$1"
  if [[ -x "$BIN_DIR/llama-server" && -f "$STAMP_FILE" ]]; then
    if [[ "$(cat "$STAMP_FILE")" == "$stamp" ]]; then
      log "✅ llama.cpp $LLAMA_TAG built แล้ว — ข้าม"
      return 0
    fi
  fi
  command -v nvcc >/dev/null 2>&1 || die "ไม่พบ nvcc — image ต้องมี CUDA toolkit (cu1320 มีให้แล้ว)"
  log "Fetching llama.cpp $LLAMA_TAG (shallow clone)..."
  if [[ -d "$SRC_DIR/.git" ]]; then
    git -C "$SRC_DIR" fetch --depth 1 --force origin "refs/tags/$LLAMA_TAG:refs/tags/$LLAMA_TAG"
    git -C "$SRC_DIR" checkout -q --force "$LLAMA_TAG"
  else
    git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$SRC_DIR"
  fi
  log "Configure: CUDA sm_$arch เท่านั้น (build เร็ว + ตรงกับ L40), Release, Ninja"
  cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_TESTS=OFF
  log "Building llama-server / llama-bench / llama-cli (-j$(nproc))..."
  cmake --build "$BUILD_DIR" --parallel "$(nproc)" --target llama-server llama-bench llama-cli
  echo "$stamp" > "$STAMP_FILE"
  log "✅ Build สำเร็จ: $("$BIN_DIR/llama-server" --version 2>&1 | head -n1)"
}

#--------------------------- 3) DOWNLOAD MODEL --------------------------------
download_model(){
  mkdir -p "$MODEL_DIR"
  local have; have="$(file_bytes "$MODEL_PATH")"
  if [[ "$have" == "$MODEL_BYTES" ]]; then
    log "✅ Model ครบแล้ว ($(numfmt --to=iec "$MODEL_BYTES")) — ข้าม download"
    return 0
  fi
  local avail; avail="$(df -B1 --output=avail "$WORK" | tail -n1 | tr -d ' ')"
  if (( avail < MODEL_BYTES - have + 2000000000 )); then
    die "พื้นที่ดิสก์ไม่พอ (ต้องเหลือ ~$(numfmt --to=iec $((MODEL_BYTES - have + 2000000000))))"
  fi
  local dl=(hf)
  if ! command -v hf >/dev/null 2>&1; then dl=(huggingface-cli); fi
  command -v "${dl[0]}" >/dev/null 2>&1 || die "ไม่พบ hf CLI"
  local extra=()
  if [[ -n "$HF_TOKEN" ]]; then extra+=(--token "$HF_TOKEN"); fi
  log "Downloading Q8_0 (~27.1 GiB) — รองรับ resume, retry 3 ครั้ง"
  local ok=0 i
  for i in 1 2 3; do
    if "${dl[@]}" download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR" "${extra[@]}"; then
      ok=1; break
    fi
    log "⚠️ ครั้งที่ $i ล้มเหลว — retry ใน 5 วินาที"; sleep 5
  done
  (( ok == 1 )) || die "Download ล้มเหลวครบ 3 ครั้ง — เช็ค network แล้วรันใหม่"
  have="$(file_bytes "$MODEL_PATH")"
  (( have > 1000000000 )) || die "ไฟล์ model ผิดปกติ (${have} bytes)"
  if [[ "$have" != "$MODEL_BYTES" ]]; then
    log "⚠️ ขนาดไม่ตรงกับที่ pin ไว้ (repo อาจอัปเดตไฟล์) — ไปต่อ"
  fi
  log "✅ Model พร้อม: $(numfmt --to=iec "$have")"
}

#--------------------------- 4) LAUNCH SERVER ---------------------------------
launch(){ # $1 = 1/0 เปิด MTP
  local use_mtp="$1"
  local args=(
    -m "$MODEL_PATH"
    --alias "$ALIAS"
    --host 0.0.0.0 --port "$PORT"
    -ngl "$NGL"
    -c "$CTX_SIZE"
    -np "$PARALLEL"
    -fa on
    -ctk "$KV_TYPE" -ctv "$KV_TYPE"
    -b "$BATCH" -ub "$UBATCH"
    --jinja
    --context-shift
    --cache-reuse 256
    --metrics
    --temp 0.7 --top-k 20 --top-p 0.8 --min-p 0.05
  )
  if [[ -n "$API_KEY" ]]; then args+=(--api-key "$API_KEY"); fi
  if [[ "$use_mtp" == "1" ]]; then
    args+=(--spec-type draft-mtp --spec-draft-n-max "$SPEC_N_MAX")
  fi
  if [[ -f "$LOG_FILE" ]]; then mv -f "$LOG_FILE" "$LOG_FILE.1"; fi
  log "Starting llama-server (MTP=$use_mtp, port $PORT)..."
  nohup "$BIN_DIR/llama-server" "${args[@]}" >"$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"
}

wait_healthy(){ # $1=timeout วินาที | return: 0=ok, 1=process ตาย, 2=timeout
  local t="$1" i=0
  while (( i < t )); do
    if ! server_alive; then return 1; fi
    if [[ "$(health_code)" == "200" ]]; then return 0; fi
    sleep 2; i=$((i+2))
  done
  return 2
}

start_with_fallback(){
  local mtp="$SPEC_MTP" rc
  launch "$mtp"
  set +e; wait_healthy 600; rc=$?; set -e
  if (( rc == 1 )) && [[ "$mtp" == "1" ]]; then
    log "⚠️ Server ตายขณะเปิด MTP — log ล่าสุด:"
    tail -n 15 "$LOG_FILE" || true
    log "↩️ Auto-fallback: ลองใหม่แบบไม่เปิด MTP"
    mtp=0
    launch 0
    set +e; wait_healthy 600; rc=$?; set -e
  fi
  if (( rc != 0 )); then
    tail -n 40 "$LOG_FILE" >&2 || true
    die "Server start ไม่สำเร็จ (rc=$rc) — ดู log: $LOG_FILE"
  fi
  log "✅ Server healthy — พร้อมใช้งาน"
}

print_info(){
  echo
  echo "=============================================================="
  echo " ✅ llama.cpp $LLAMA_TAG | $ALIAS | port $PORT"
  echo " 🧠 ctx=$CTX_SIZE  slots=$PARALLEL  KV=$KV_TYPE  ubatch=$UBATCH"
  echo " 🌐 Web UI (ใน pod): http://127.0.0.1:$PORT"
  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo " 🌐 RunPod Proxy  : https://${RUNPOD_POD_ID}-${PORT}.proxy.runpod.net"
  fi
  echo " 🔌 OpenAI API    : /v1/chat/completions  (model: $ALIAS)"
  if [[ -n "$API_KEY" ]]; then
    echo " 🔑 API Key: ตั้งค่าแล้ว ✅"
  else
    echo " ⚠️ ยังไม่ตั้ง API_KEY — ใครรู้ URL proxy ก็ยิงได้ (แนะนำ: API_KEY=xxx bash $0)"
  fi
  echo " 📄 Log: $LOG_FILE | หยุด: bash $0 stop | ดู log: bash $0 logs"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true
  echo "=============================================================="
}

#--------------------------- COMMANDS -----------------------------------------
cmd_start(){
  command -v nvidia-smi >/dev/null 2>&1 || die "ไม่พบ nvidia-smi — pod นี้ไม่มี GPU?"
  local gpu cc arch vram
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')"
  arch="${cc:-89}"
  if ! [[ "$arch" =~ ^[0-9]+$ ]]; then arch=89; fi
  vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)"
  log "GPU: $gpu (sm_$arch, ${vram} MiB)"
  if (( vram < 40000 )); then log "⚠️ VRAM < 40GB — Q8_0 27B อาจไม่พอ"; fi

  if server_alive && [[ "$(health_code)" == "200" ]]; then
    log "✅ Server รันอยู่แล้ว (PID $(server_pid))"
    print_info; return 0
  fi
  if [[ "$(health_code)" == "200" ]]; then
    die "พอร์ต $PORT มี server อื่นรันอยู่ (ไม่ใช่ของสคริปต์นี้) — หยุดก่อน"
  fi
  stop_server   # เคลียร์ pid ค้าง (ถ้ามี)

  mkdir -p "$LOG_DIR"
  install_deps
  build_llama "$arch"
  download_model
  start_with_fallback
  print_info
}

cmd_bench(){
  if [[ "$(health_code)" == "200" ]]; then die "หยุด server ก่อน (bash $0 stop) — bench ต้องใช้ VRAM เต็ม"; fi
  [[ -x "$BIN_DIR/llama-bench" ]] || die "ยังไม่มี llama-bench — รัน start ก่อน"
  [[ -f "$MODEL_PATH" ]] || die "ไม่พบไฟล์ model"
  "$BIN_DIR/llama-bench" -m "$MODEL_PATH" -ngl 999 -fa on \
    -ctk "$KV_TYPE" -ctv "$KV_TYPE" -b "$BATCH" -ub "$UBATCH" -p 2048 -n 256 -r 2
}

cmd_status(){
  echo "health: $(health_code)"
  if server_alive; then echo "pid: $(server_pid) ✅"; else echo "pid: not running"; fi
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
}

case "${1:-start}" in
  start)   cmd_start ;;
  stop)    stop_server; log "Stopped" ;;
  restart) stop_server; cmd_start ;;
  status)  cmd_status ;;
  logs)    [[ -f "$LOG_FILE" ]] || die "ยังไม่มี log"; tail -n 100 -f "$LOG_FILE" ;;
  bench)   cmd_bench ;;
  *)       die "Usage: bash $0 [start|stop|restart|status|logs|bench]" ;;
esac
#===============================================================================
# หมายเหตุ VRAM (L40 48GB, weights ~27.1 GiB + MTP ~0.4 + buffers ~2):
#   CTX_SIZE=32768  KV q8_0 → ใช้รวม ~33-34 GiB (default ปลอดภัย)
#   CTX_SIZE=65536  → ~36-38 GiB | CTX_SIZE=131072 → ~44-46 GiB (ชิดเพดาน)
#   อยากยาวกว่า 128K → เปลี่ยน KV_TYPE=q4_0 (คุณภาพ KV ลดลงเล็กน้อย)
#===============================================================================
