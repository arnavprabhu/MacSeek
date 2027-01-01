#!/usr/bin/env bash
# Local and CI Metal 4 GPU verification gate (SPEC.md §6).
# Runs portable CPU tests (optional) + all metal_gpu CTest suites on Apple Silicon,
# and optionally Gate C model-level checks under tools/modellock.sh.
#
# Usage: tools/metal_gate.sh [options]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
SKIP_BUILD=0
GPU_ONLY=0
RUN_MODEL_GATE=0
REQUIRE_QUICK=0
GPU_FILTER=""
JOBS=""

usage() {
  cat <<'EOF'
Usage: tools/metal_gate.sh [options]

Automates SPEC.md §6 verification on Apple Silicon Macs (macOS 26+, Metal 4).

Options:
  --build-dir DIR     Build directory (default: <repo>/build)
  --skip-build        Skip CMake configure and build steps
  --gpu-only          Run only metal_gpu tests (skip cpu-labeled tests)
  --filter REGEX      Filter metal_gpu CTest targets with -R REGEX
  --model-gate        Also run Gate C model-level checks under tools/modellock.sh
  --require-quick     With --model-gate, fail if 200K snapshot/baseline is missing
  --jobs N            Parallel build jobs (default: hw.ncpu)
  -h, --help          Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir)
      [ $# -ge 2 ] || { echo "error: --build-dir requires a path" >&2; exit 2; }
      BUILD_DIR="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --gpu-only)
      GPU_ONLY=1
      shift
      ;;
    --filter)
      [ $# -ge 2 ] || { echo "error: --filter requires a regex" >&2; exit 2; }
      GPU_FILTER="$2"
      shift 2
      ;;
    --model-gate)
      RUN_MODEL_GATE=1
      shift
      ;;
    --require-quick)
      REQUIRE_QUICK=1
      shift
      ;;
    --jobs)
      [ $# -ge 2 ] || { echo "error: --jobs requires a number" >&2; exit 2; }
      JOBS="$2"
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

case "$BUILD_DIR" in
  /*) ;;
  *) BUILD_DIR="$REPO_ROOT/$BUILD_DIR" ;;
esac

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "error: metal_gate.sh requires Apple Silicon macOS (got $(uname -s)/$(uname -m))" >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion)"
MACOS_MAJOR="${MACOS_VER%%.*}"
MEM_BYTES="$(sysctl -n hw.memsize)"
MEM_GB="$((MEM_BYTES / 1073741824))"
if [ -z "$JOBS" ]; then
  JOBS="$(sysctl -n hw.ncpu)"
fi

echo "== MacSeek Metal GPU Gate =="
echo "  host:   macOS ${MACOS_VER} (arm64), ${MEM_GB} GiB RAM, ${JOBS} CPUs"
echo "  build:  ${BUILD_DIR}"
echo "  swap:   $(sysctl -n vm.swapusage)"

if [ "${MACOS_MAJOR:-0}" -lt 26 ] && [ "${MACSEEK_GATE_ALLOW_OLD_OS:-0}" != "1" ]; then
  echo "error: macOS 26+ (Metal 4) is required (detected ${MACOS_VER}); set MACSEEK_GATE_ALLOW_OLD_OS=1 to override" >&2
  exit 1
fi

if [ "$MEM_GB" -lt 64 ]; then
  if [ "$RUN_MODEL_GATE" -eq 1 ]; then
    echo "error: --model-gate requires a 64GB+ Mac (detected ${MEM_GB} GiB RAM)" >&2
    exit 1
  fi
  echo "warning: detected ${MEM_GB} GiB RAM (< 64 GiB); running synthetic GPU tests only" >&2
fi

if [ "$SKIP_BUILD" -eq 0 ]; then
  CMAKE_ARGS=(-S "$REPO_ROOT" -B "$BUILD_DIR" -DMACSEEK_BUILD_METAL=ON -DCMAKE_BUILD_TYPE=Release)
  if [ ! -f "$BUILD_DIR/CMakeCache.txt" ] && command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
  fi
  if command -v node >/dev/null 2>&1; then
    CMAKE_ARGS+=(-DMACSEEK_REQUIRE_NODE_TESTS=ON)
  fi
  echo "== Configure & Build =="
  cmake "${CMAKE_ARGS[@]}"
  cmake --build "$BUILD_DIR" --parallel "$JOBS"
fi

if [ "$GPU_ONLY" -eq 0 ]; then
  echo "== Gate A (CPU): ctest -L cpu =="
  ctest --test-dir "$BUILD_DIR" -L cpu --no-tests=error --output-on-failure
fi

echo "== Gate A (Metal GPU): ctest -L metal_gpu =="
GPU_CTEST_ARGS=(--test-dir "$BUILD_DIR" -L metal_gpu --no-tests=error --output-on-failure)
if [ -n "$GPU_FILTER" ]; then
  GPU_CTEST_ARGS+=(-R "$GPU_FILTER")
fi
ctest "${GPU_CTEST_ARGS[@]}"

if [ "$RUN_MODEL_GATE" -eq 1 ]; then
  echo "== Gate C (Model-level checks) =="
  MODEL_PATH="$(python3 "$REPO_ROOT/tools/model_path.py" 2>/dev/null || true)"
  if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
    echo "error: --model-gate requested, but model GGUF was not found via tools/model_path.py" >&2
    exit 1
  fi
  echo "  model:  ${MODEL_PATH}"
  SWAP_BEFORE="$(sysctl -n vm.swapusage)"
  echo "  swap before: ${SWAP_BEFORE}"

  if [ -x "$BUILD_DIR/test_rollback_checkpoint" ]; then
    MACSEEK_TEST_MODEL=1 "$REPO_ROOT/tools/modellock.sh" "$BUILD_DIR/test_rollback_checkpoint" --model
  fi

  STATE_PATH="${MACSEEK_STATE:-$REPO_ROOT/logs/state/s200k.state}"
  QBASE_DIR="${MACSEEK_QBASE:-$REPO_ROOT/logs/quality/base}"
  if [ -f "$STATE_PATH" ] && [ -d "$QBASE_DIR" ]; then
    GATE_LABEL="metal_gate_$(date +%Y%m%d_%H%M%S)"
    MACSEEK_BIN="$BUILD_DIR/macseek" "$REPO_ROOT/tools/quick.sh" "$GATE_LABEL"
  elif [ "$REQUIRE_QUICK" -eq 1 ]; then
    echo "error: --require-quick set, but snapshot (${STATE_PATH}) or quality baseline (${QBASE_DIR}) is missing" >&2
    exit 1
  else
    echo "note: skipping tools/quick.sh (200K snapshot or quality baseline not found at ${STATE_PATH} / ${QBASE_DIR})"
  fi

  SWAP_AFTER="$(sysctl -n vm.swapusage)"
  echo "  swap after:  ${SWAP_AFTER}"
fi

echo "== Metal GPU Gate PASSED =="
echo "  swap:   $(sysctl -n vm.swapusage)"
