#!/usr/bin/env bash
# Package a relocatable macOS arm64 (Metal 4) release tarball + SHA-256 checksum.
#
# Usage: tools/package_release.sh [--version TAG] [--build-dir DIR] [--out-dir DIR] [--skip-build]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION=""
BUILD_DIR="$REPO_ROOT/build"
OUT_DIR="$REPO_ROOT/dist"
APPLE_MCPU="${MACSEEK_APPLE_MCPU:-apple-m1}"
SKIP_BUILD=0

usage() {
  cat <<'EOF'
Usage: tools/package_release.sh [options]

Build and package a relocatable MacSeek macOS arm64 release tarball + .sha256.

Options:
  --version TAG       Release version label (default: git describe --tags --always)
  --build-dir DIR     CMake build directory (default: <repo>/build)
  --out-dir DIR       Output directory for release artifacts (default: <repo>/dist)
  --mcpu CPU          Apple Silicon -mcpu target (default: apple-m1 for portable releases)
  --skip-build        Reuse existing build artifacts in --build-dir
  -h, --help          Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --version)
      [ $# -ge 2 ] || { echo "error: --version requires a value" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --build-dir)
      [ $# -ge 2 ] || { echo "error: --build-dir requires a path" >&2; exit 2; }
      BUILD_DIR="$2"
      shift 2
      ;;
    --out-dir)
      [ $# -ge 2 ] || { echo "error: --out-dir requires a path" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --mcpu)
      [ $# -ge 2 ] || { echo "error: --mcpu requires a CPU target" >&2; exit 2; }
      APPLE_MCPU="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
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

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "error: package_release.sh requires Apple Silicon macOS (got $(uname -s)/$(uname -m))" >&2
  exit 1
fi

case "$BUILD_DIR" in
  /*) ;;
  *) BUILD_DIR="$REPO_ROOT/$BUILD_DIR" ;;
esac
case "$OUT_DIR" in
  /*) ;;
  *) OUT_DIR="$REPO_ROOT/$OUT_DIR" ;;
esac

if [ -z "$VERSION" ]; then
  VERSION="$(git -C "$REPO_ROOT" describe --tags --always 2>/dev/null || echo "dev")"
fi

if [ "$SKIP_BUILD" -eq 0 ]; then
  CMAKE_ARGS=(-S "$REPO_ROOT" -B "$BUILD_DIR" -DMACSEEK_BUILD_METAL=ON -DCMAKE_BUILD_TYPE=Release "-DMACSEEK_APPLE_MCPU=${APPLE_MCPU}")
  if [ ! -f "$BUILD_DIR/CMakeCache.txt" ] && command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
  fi
  cmake "${CMAKE_ARGS[@]}"
  cmake --build "$BUILD_DIR" --target macseek metallib --parallel "$(sysctl -n hw.ncpu)"
fi

if [ ! -x "$BUILD_DIR/macseek" ]; then
  echo "error: built binary not found at $BUILD_DIR/macseek" >&2
  exit 1
fi
if [ ! -f "$BUILD_DIR/macseek.metallib" ] && [ ! -f "$BUILD_DIR/macseek.metal" ]; then
  echo "error: neither macseek.metallib nor macseek.metal found in $BUILD_DIR" >&2
  exit 1
fi

PKG_NAME="macseek-${VERSION}-macos-arm64"
TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

STAGE="$TMP_DIR/$PKG_NAME"
mkdir -p "$STAGE/bin" "$STAGE/libexec" "$STAGE/share/macseek/web" "$STAGE/tools"

cp "$BUILD_DIR/macseek" "$STAGE/libexec/macseek"
chmod 755 "$STAGE/libexec/macseek"

if [ -f "$BUILD_DIR/macseek.metallib" ]; then
  cp "$BUILD_DIR/macseek.metallib" "$STAGE/share/macseek/macseek.metallib"
fi
if [ -f "$BUILD_DIR/macseek.metal" ]; then
  cp "$BUILD_DIR/macseek.metal" "$STAGE/share/macseek/macseek.metal"
fi
cp "$REPO_ROOT/web/index.html" "$STAGE/share/macseek/web/index.html"
cp "$REPO_ROOT/tools/preflight.sh" "$STAGE/tools/preflight.sh"
cp "$REPO_ROOT/tools/model_path.py" "$STAGE/tools/model_path.py"
cp "$REPO_ROOT/tools/modellock.sh" "$STAGE/tools/modellock.sh"
cp "$REPO_ROOT/README.md" "$STAGE/README.md"
cp "$REPO_ROOT/LICENSE" "$STAGE/LICENSE"
chmod 755 "$STAGE/tools/preflight.sh" "$STAGE/tools/modellock.sh"

# Relocatable wrapper: resolves bundled metallib/metal and web UI relative to install prefix.
cat <<'EOF' > "$STAGE/bin/macseek"
#!/usr/bin/env bash
set -euo pipefail
SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
PREFIX="$(cd "$SELF_DIR/.." && pwd)"

if [ -z "${MACSEEK_METALLIB:-}" ]; then
  if [ -f "$PREFIX/share/macseek/macseek.metallib" ]; then
    export MACSEEK_METALLIB="$PREFIX/share/macseek/macseek.metallib"
  elif [ -f "$PREFIX/share/macseek/macseek.metal" ]; then
    export MACSEEK_METALLIB="$PREFIX/share/macseek/macseek.metal"
  fi
fi

# When invoking `macseek serve` without an explicit --ui flag, point to the bundled web UI.
if [ "${1:-}" = "serve" ]; then
  HAS_UI=0
  for arg in "$@"; do
    case "$arg" in
      --ui|--ui=*) HAS_UI=1 ;;
    esac
  done
  if [ "$HAS_UI" -eq 0 ] && [ -f "$PREFIX/share/macseek/web/index.html" ]; then
    shift
    exec "$PREFIX/libexec/macseek" serve --ui "$PREFIX/share/macseek/web/index.html" "$@"
  fi
fi

exec "$PREFIX/libexec/macseek" "$@"
EOF
chmod 755 "$STAGE/bin/macseek"

mkdir -p "$OUT_DIR"
TARBALL="$OUT_DIR/${PKG_NAME}.tar.gz"
tar -C "$TMP_DIR" -czf "$TARBALL" "$PKG_NAME"
(cd "$OUT_DIR" && shasum -a 256 "${PKG_NAME}.tar.gz" > "${PKG_NAME}.tar.gz.sha256")

# Smoke-test the extracted tarball from an isolated directory.
VERIFY_DIR="$TMP_DIR/verify"
mkdir -p "$VERIFY_DIR"
tar -C "$VERIFY_DIR" -xzf "$TARBALL"
"$VERIFY_DIR/$PKG_NAME/bin/macseek" --help >/dev/null
"$VERIFY_DIR/$PKG_NAME/bin/macseek" serve --help >/dev/null

echo "Packaged release:"
echo "  $TARBALL"
echo "  ${TARBALL}.sha256"
cat "${TARBALL}.sha256"
