#!/usr/bin/env bash
set -euo pipefail

# Build and package a self-contained Linux release zip for Tsuki (no Rust/CUDA toolchain needed for end users).
# Usage: ./scripts/package-zip.sh [--version X.Y.Z] [--cuda-arch sm_121] [--out-dir DIR] [--skip-build]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VERSION=""
CUDA_ARCH=""
OUT_DIR="$REPO_ROOT/dist"
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)    VERSION="$2"; shift 2 ;;
    --cuda-arch)  CUDA_ARCH="$2"; shift 2 ;;
    --out-dir)    OUT_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: ./scripts/package-zip.sh [--version X.Y.Z] [--cuda-arch sm_XX] [--out-dir DIR] [--skip-build]"
      exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$VERSION" ]]; then
  VERSION="$(awk -F'"' '/^version[[:space:]]*=/{print $2; exit}' "$REPO_ROOT/Cargo.toml")"
  VERSION="${VERSION:-0.1.0}"
fi

mkdir -p "$OUT_DIR"

BUILT_BIN="$REPO_ROOT/target/release/tsuki"
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  if [[ -n "$CUDA_ARCH" ]]; then
    echo "[package] Building tsuki (release, SMALLTIDE_CUDA_ARCH=$CUDA_ARCH)..."
    (cd "$REPO_ROOT" && SMALLTIDE_CUDA_ARCH="$CUDA_ARCH" cargo build --release)
  else
    echo "[package] Building tsuki (release, default CUDA arches)..."
    (cd "$REPO_ROOT" && env -u SMALLTIDE_CUDA_ARCH cargo build --release)
  fi
fi

if [[ ! -x "$BUILT_BIN" ]]; then
  echo "ERROR: tsuki binary not found at $BUILT_BIN. Run without --skip-build or build it first." >&2
  exit 1
fi

ARCH="$(uname -m)"
ARCH_SUFFIX=""
[[ -n "$CUDA_ARCH" ]] && ARCH_SUFFIX="-${CUDA_ARCH}"
BUNDLE_NAME="tsuki-v${VERSION}-linux-${ARCH}${ARCH_SUFFIX}"
STAGE_PARENT="$OUT_DIR/_stage_${BUNDLE_NAME}"
STAGE_DIR="$STAGE_PARENT/tsuki"

rm -rf "$STAGE_PARENT"
mkdir -p "$STAGE_DIR/canaries" "$STAGE_DIR/tasks" "$STAGE_DIR/examples/try_1night"

# 1. Core runtime binary and top-level scripts/docs (intentionally omits Cargo.toml so install.sh uses prebuilt mode)
cp "$BUILT_BIN" "$STAGE_DIR/tsuki"
chmod +x "$STAGE_DIR/tsuki"
for f in install.sh tsuki-proxy.sh run-tonight.sh tsuki.env.example README.md; do
  [[ -f "$REPO_ROOT/$f" ]] && cp "$REPO_ROOT/$f" "$STAGE_DIR/$f"
done
chmod +x "$STAGE_DIR/install.sh" "$STAGE_DIR/tsuki-proxy.sh" "$STAGE_DIR/run-tonight.sh" 2>/dev/null || true

# 2. Python waking-log proxy package (only .py files, never __pycache__)
(cd "$REPO_ROOT" && find tsuki -type f -name '*.py' -print0) | while IFS= read -r -d '' rel; do
  mkdir -p "$STAGE_DIR/$(dirname "$rel")"
  cp "$REPO_ROOT/$rel" "$STAGE_DIR/$rel"
done

# 3. Canaries
for cf in broad50_base_eval.json broad50_prompts.jsonl; do
  [[ -f "$REPO_ROOT/canaries/$cf" ]] && cp "$REPO_ROOT/canaries/$cf" "$STAGE_DIR/canaries/$cf"
done

# 4. Bundled tasks (exclude local distilled_waking.jsonl)
for tf in "$REPO_ROOT"/tasks/*.jsonl; do
  [[ -f "$tf" ]] || continue
  [[ "$(basename "$tf")" == "distilled_waking.jsonl" ]] && continue
  cp "$tf" "$STAGE_DIR/tasks/"
done

# 5. 1-Night A/B starter kit
for ef in README.md run_1night_ab.sh; do
  [[ -f "$REPO_ROOT/examples/try_1night/$ef" ]] && cp "$REPO_ROOT/examples/try_1night/$ef" "$STAGE_DIR/examples/try_1night/$ef"
done
chmod +x "$STAGE_DIR/examples/try_1night/run_1night_ab.sh" 2>/dev/null || true

ZIP_PATH="$OUT_DIR/${BUNDLE_NAME}.zip"
rm -f "$ZIP_PATH"

if command -v zip >/dev/null 2>&1; then
  (cd "$STAGE_PARENT" && zip -rq "$ZIP_PATH" tsuki)
else
  python3 - "$STAGE_PARENT" "$ZIP_PATH" <<'PY'
import os, sys, zipfile
root, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for dirpath, _, filenames in os.walk(os.path.join(root, "tsuki")):
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            zf.write(full, os.path.relpath(full, root))
PY
fi

rm -rf "$STAGE_PARENT"

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$OUT_DIR" && sha256sum "$(basename "$ZIP_PATH")" > "$(basename "$ZIP_PATH").sha256")
  cat "${ZIP_PATH}.sha256"
fi

echo "[package] Done -> $ZIP_PATH"
