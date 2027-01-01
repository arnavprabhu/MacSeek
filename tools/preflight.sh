#!/usr/bin/env bash
# Preflight environment checker for MacSeek (64GB+ Macs, macOS 26+, Metal 4).
# Checks OS, architecture, unified RAM, swap, build toolchain, free disk space,
# and GGUF split completeness before building or downloading a ~233 GB model.
#
# Usage: tools/preflight.sh [--build-only] [--model-dir DIR]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_ONLY=0
MODEL_DIR_ARG=""
PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

usage() {
  cat <<'EOF'
Usage: tools/preflight.sh [options]

Validate system requirements, build tools, disk space, and GGUF splits before
building MacSeek or downloading DeepSeek-V4.1-Flash (~233 GB).

Options:
  --build-only        Check platform and build toolchain only (do not fail if model is absent)
  --model-dir DIR     Override MACSEEK_MODEL_DIR for model and disk checks
  -h, --help          Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --build-only)
      BUILD_ONLY=1
      shift
      ;;
    --model-dir)
      [ $# -ge 2 ] || { echo "error: --model-dir requires a directory" >&2; exit 2; }
      MODEL_DIR_ARG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ok()   { PASS_COUNT=$((PASS_COUNT + 1)); printf "  [OK]   %s\n" "$1"; }
warn() { WARN_COUNT=$((WARN_COUNT + 1)); printf "  [WARN] %s\n" "$1"; }
fail() { FAIL_COUNT=$((FAIL_COUNT + 1)); printf "  [FAIL] %s\n" "$1"; }

ver_ge() {
  # Compare dot-separated major.minor (returns 0 if $1 >= $2)
  local a_maj a_min b_maj b_min
  a_maj="${1%%.*}"
  a_min="${1#*.}"; a_min="${a_min%%.*}"
  b_maj="${2%%.*}"
  b_min="${2#*.}"; b_min="${b_min%%.*}"
  if [ "${a_maj:-0}" -gt "${b_maj:-0}" ]; then return 0; fi
  if [ "${a_maj:-0}" -lt "${b_maj:-0}" ]; then return 1; fi
  [ "${a_min:-0}" -ge "${b_min:-0}" ]
}

echo "== MacSeek Preflight Check =="

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

echo ""
echo "1. Platform & Hardware"
if [ "$OS_NAME" = "Darwin" ] && [ "$ARCH_NAME" = "arm64" ]; then
  MACOS_VER="$(sw_vers -productVersion)"
  MACOS_MAJOR="${MACOS_VER%%.*}"
  if [ "${MACOS_MAJOR:-0}" -ge 26 ]; then
    ok "macOS ${MACOS_VER} (${ARCH_NAME}) — Metal 4 supported"
  else
    fail "macOS ${MACOS_VER} detected; macOS 26+ (Metal 4) is required for GPU inference"
  fi

  MEM_BYTES="$(sysctl -n hw.memsize)"
  MEM_GIB="$((MEM_BYTES / 1073741824))"
  if [ "$MEM_GIB" -ge 64 ]; then
    ok "Unified memory: ${MEM_GIB} GiB (>= 64 GiB)"
  else
    fail "Unified memory: ${MEM_GIB} GiB (< 64 GiB required for DeepSeek-V4.1-Flash streaming)"
  fi

  SWAP_INFO="$(sysctl -n vm.swapusage 2>/dev/null || true)"
  if [ -n "$SWAP_INFO" ]; then
    ok "Swap status: ${SWAP_INFO}"
  fi

  WIRED_LIM="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || true)"
  if [ -n "$WIRED_LIM" ] && [ "$WIRED_LIM" != "0" ]; then
    ok "iogpu.wired_limit_mb=${WIRED_LIM} MiB"
  else
    warn "iogpu.wired_limit_mb is default/unset (optional tuning for maximum GPU working set on 64GB+ Macs)"
  fi
else
  warn "Platform ${OS_NAME}/${ARCH_NAME} — Metal 4 GPU engine requires Apple Silicon macOS 26+; CPU-only builds work via -DMACSEEK_BUILD_METAL=OFF"
fi

echo ""
echo "2. Build Toolchain"
if [ "$OS_NAME" = "Darwin" ]; then
  if xcode-select -p >/dev/null 2>&1; then
    ok "Xcode Command Line Tools: $(xcode-select -p)"
  else
    fail "Xcode Command Line Tools missing (run: xcode-select --install)"
  fi
fi

if command -v clang++ >/dev/null 2>&1; then
  ok "C++ compiler: $(clang++ --version | head -n 1)"
elif command -v c++ >/dev/null 2>&1; then
  ok "C++ compiler: $(c++ --version | head -n 1)"
else
  fail "No C++20 compiler found (install Xcode CLT or clang++/g++)"
fi

if command -v cmake >/dev/null 2>&1; then
  CMAKE_VER="$(cmake --version | head -n 1 | awk '{print $3}')"
  if ver_ge "$CMAKE_VER" "3.26"; then
    ok "CMake ${CMAKE_VER} (>= 3.26)"
  else
    fail "CMake ${CMAKE_VER} found, but >= 3.26 is required (brew upgrade cmake)"
  fi
else
  fail "CMake not found (brew install cmake)"
fi

if command -v ninja >/dev/null 2>&1; then
  ok "Ninja $(ninja --version)"
else
  warn "Ninja not found (optional but recommended: brew install ninja)"
fi

if command -v ccache >/dev/null 2>&1; then
  ok "ccache available"
else
  warn "ccache not found (optional for faster rebuilds: brew install ccache)"
fi

if [ "$OS_NAME" = "Darwin" ]; then
  if xcrun -sdk macosx -f metal >/dev/null 2>&1 && xcrun -sdk macosx -f metallib >/dev/null 2>&1; then
    ok "Offline Metal CLI (metal + metallib) available for build-time shader precompilation"
  else
    warn "Offline Metal CLI not found; build will fall back cleanly to runtime-compiled macseek.metal"
  fi
fi

if command -v python3 >/dev/null 2>&1; then
  ok "Python: $(python3 --version 2>&1)"
else
  fail "python3 not found (needed by tools/model_path.py and helper scripts)"
fi

if command -v node >/dev/null 2>&1; then
  ok "Node.js $(node --version) (enables web UI tests)"
else
  warn "Node.js not found (optional; needed only for test_web_markdown / test_web_ui)"
fi

if command -v hf >/dev/null 2>&1 || command -v huggingface-cli >/dev/null 2>&1; then
  ok "Hugging Face CLI installed"
else
  warn "Hugging Face CLI not found (install with: pip install -U huggingface_hub)"
fi

echo ""
echo "3. Model & Storage"
if [ -n "$MODEL_DIR_ARG" ]; then
  export MACSEEK_MODEL_DIR="$MODEL_DIR_ARG"
fi

MODEL_PATH=""
if command -v python3 >/dev/null 2>&1 && [ -f "$REPO_ROOT/tools/model_path.py" ]; then
  MODEL_PATH="$(python3 "$REPO_ROOT/tools/model_path.py" 2>/dev/null || true)"
fi

if [ -n "$MODEL_PATH" ] && [ -f "$MODEL_PATH" ]; then
  MODEL_DIR="$(dirname "$MODEL_PATH")"
  ok "Model split 1 found: ${MODEL_PATH}"

  # Verify all splits when filename follows *-00001-of-0000N.gguf
  BASE_NAME="$(basename "$MODEL_PATH")"
  if grep -Eq -- '-[0-9]{5}-of-[0-9]{5}\.gguf$' <<< "$BASE_NAME"; then
    PREFIX="${BASE_NAME%-?????-of-?????.gguf}"
    TOTAL_STR="$(echo "$BASE_NAME" | sed -E 's/.*-of-([0-9]{5})\.gguf$/\1/')"
    TOTAL_N=$((10#$TOTAL_STR))
    MISSING=0
    TOTAL_BYTES=0
    i=1
    while [ "$i" -le "$TOTAL_N" ]; do
      SPLIT_F="$(printf '%s/%s-%05d-of-%05d.gguf' "$MODEL_DIR" "$PREFIX" "$i" "$TOTAL_N")"
      if [ ! -s "$SPLIT_F" ]; then
        fail "Missing or empty split ${i}/${TOTAL_N}: ${SPLIT_F}"
        MISSING=$((MISSING + 1))
      else
        SZ="$(stat -f%z "$SPLIT_F" 2>/dev/null || stat -c%s "$SPLIT_F" 2>/dev/null || echo 0)"
        TOTAL_BYTES=$((TOTAL_BYTES + SZ))
      fi
      i=$((i + 1))
    done
    if [ "$MISSING" -eq 0 ]; then
      TOTAL_GB="$((TOTAL_BYTES / 1000000000))"
      ok "All ${TOTAL_N}/${TOTAL_N} GGUF splits present (~${TOTAL_GB} GB)"
    fi
  fi

  MMPROJ_FOUND="$(find "$MODEL_DIR" -maxdepth 1 -iname '*mmproj*.gguf' 2>/dev/null | head -n 1 || true)"
  if [ -n "$MMPROJ_FOUND" ]; then
    ok "Optional vision projector found: $(basename "$MMPROJ_FOUND")"
  fi
else
  # Determine target download directory for free space check
  TARGET_DIR="${MACSEEK_MODEL_DIR:-}"
  if [ -z "$TARGET_DIR" ]; then
    if [ -n "${HF_HUB_CACHE:-}" ]; then
      TARGET_DIR="$HF_HUB_CACHE"
    elif [ -n "${HF_HOME:-}" ]; then
      TARGET_DIR="$HF_HOME/hub"
    else
      TARGET_DIR="$HOME/.cache/huggingface/hub"
    fi
  fi
  CHECK_DIR="$TARGET_DIR"
  while [ ! -d "$CHECK_DIR" ] && [ "$CHECK_DIR" != "/" ]; do
    CHECK_DIR="$(dirname "$CHECK_DIR")"
  done
  AVAIL_KB="$(df -Pk "$CHECK_DIR" | awk 'NR==2 {print $4}')"
  AVAIL_GIB="$((AVAIL_KB / 1048576))"

  if [ "$BUILD_ONLY" -eq 1 ]; then
    warn "Model GGUF not found yet (ignored under --build-only); ${AVAIL_GIB} GiB free on ${CHECK_DIR}"
  else
    warn "Model GGUF not found; download with: hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include \"UD-IQ1_S/*.gguf\""
    if [ "$AVAIL_GIB" -ge 245 ]; then
      ok "Free disk space on ${CHECK_DIR}: ${AVAIL_GIB} GiB (>= 245 GiB recommended)"
    else
      fail "Free disk space on ${CHECK_DIR}: ${AVAIL_GIB} GiB (< 245 GiB required for ~233 GB model download)"
    fi
  fi
fi

echo ""
echo "4. Existing Build"
if [ -x "$REPO_ROOT/build/macseek" ]; then
  ok "Built binary present: build/macseek"
else
  warn "build/macseek not built yet (build with: cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build)"
fi

echo ""
echo "== Summary: ${PASS_COUNT} ok, ${WARN_COUNT} warnings, ${FAIL_COUNT} failed =="
if [ "$FAIL_COUNT" -gt 0 ]; then
  exit 1
fi
