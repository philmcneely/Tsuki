#!/usr/bin/env bash
set -euo pipefail

# Tsuki (月) — One-Command Linux / DGX Spark Installer
# Works on x86_64 and aarch64 (NVIDIA DGX Spark GB10 sm_121) CUDA machines,
# both from a git checkout (builds from source) and from a prebuilt release zip.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMALLTIDE_DIR="${SMALLTIDE_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)/smalltide}"
DREAM_TIME="00:00"
IDLE_MINS="20"
NO_SCHEDULE=0
DREAM_TIME_SET=0
IDLE_MINS_SET=0
NO_ENV_PATCH=0
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smalltide-dir) SMALLTIDE_DIR="$2"; shift 2 ;;
    --dream-time)    DREAM_TIME="$2"; DREAM_TIME_SET=1; shift 2 ;;
    --idle-mins)     IDLE_MINS="$2"; IDLE_MINS_SET=1; shift 2 ;;
    --no-schedule)   NO_SCHEDULE=1; shift ;;
    --no-env-patch)  NO_ENV_PATCH=1; shift ;;
    --skip-build)    SKIP_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: ./install.sh [--smalltide-dir DIR] [--dream-time HH:MM] [--idle-mins N] [--no-schedule] [--no-env-patch] [--skip-build]"
      exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

echo "=== Tsuki (月) Linux Installer ==="
echo "  Tsuki dir     : $SCRIPT_DIR"
echo "  SmallTide dir : $SMALLTIDE_DIR"

SMALLTIDE_FOUND=1
if [[ ! -d "$SMALLTIDE_DIR" ]]; then
  SMALLTIDE_FOUND=0
  if [[ "$NO_ENV_PATCH" -eq 0 ]]; then
    echo "WARNING: SmallTide folder not found at $SMALLTIDE_DIR; Tsuki still installs, but no .env preset is patched." >&2
    echo "Pass --smalltide-dir DIR (a git clone or an unpacked zip) to wire SMALLTIDE_OVERLAY in." >&2
  fi
fi

# Ensure directories exist
mkdir -p "$SCRIPT_DIR/overlays/current" "$SCRIPT_DIR/skills" "$SCRIPT_DIR/reports" "$SCRIPT_DIR/tasks" "$SCRIPT_DIR/data/waking_logs"

# Build from source, or use bundled prebuilt binary from a release zip
IS_PREBUILT=0
if [[ ! -f "$SCRIPT_DIR/Cargo.toml" && -x "$SCRIPT_DIR/tsuki" ]]; then
  IS_PREBUILT=1
  TSUKI_BIN="./tsuki"
  echo "[1/3] Using prebuilt tsuki binary (release zip): $TSUKI_BIN"
elif [[ "$SKIP_BUILD" -eq 0 ]]; then
  if [[ ! -f "$SCRIPT_DIR/Cargo.toml" ]]; then
    echo "ERROR: Neither Cargo.toml nor executable ./tsuki found in $SCRIPT_DIR." >&2
    exit 1
  fi
  # Detect CUDA compute capability (e.g. 12.1 -> sm_121 on DGX Spark, 12.0 -> sm_120 on Blackwell)
  if [[ -z "${SMALLTIDE_CUDA_ARCH:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
    if [[ -n "$CC" ]]; then
      export SMALLTIDE_CUDA_ARCH="sm_${CC}"
      echo "  Detected GPU  : $SMALLTIDE_CUDA_ARCH"
    fi
  fi

  # Tsuki builds its own copy of the SmallTide engine at the commit pinned in Cargo.toml; your SmallTide
  # folder (git or zip, any version) is only used for its .env presets and models.
  echo "[1/3] Building pure-Rust tsuki (release; the first build fetches the pinned SmallTide engine source)..."
  (cd "$SCRIPT_DIR" && cargo build --release)
  TSUKI_BIN="./target/release/tsuki"
else
  if [[ -x "$SCRIPT_DIR/target/release/tsuki" ]]; then
    TSUKI_BIN="./target/release/tsuki"
  elif [[ -x "$SCRIPT_DIR/tsuki" ]]; then
    TSUKI_BIN="./tsuki"
  else
    TSUKI_BIN="./target/release/tsuki"
  fi
  echo "[1/3] Skipping build (--skip-build): $TSUKI_BIN"
fi

# Patch SmallTide .env.qwen4* presets (or .env fallback) with SMALLTIDE_OVERLAY
OVERLAY_TARGET="$SCRIPT_DIR/overlays/current/overlay.safetensors"
if [[ "$NO_ENV_PATCH" -eq 1 ]]; then
  echo "[2/3] Skipping .env patch (--no-env-patch)"
elif [[ "$SMALLTIDE_FOUND" -eq 0 ]]; then
  echo "[2/3] Skipping .env patch (SmallTide folder not found)"
else
  echo "[2/3] Wiring SMALLTIDE_OVERLAY into SmallTide .env files..."
  PATCHED_ANY=0
  for envf in "$SMALLTIDE_DIR"/.env.qwen4*; do
    [[ -f "$envf" ]] || continue
    [[ "$envf" == *.example || "$envf" == *.bak ]] && continue
    PATCHED_ANY=1
    if ! grep -qE '^[[:space:]]*SMALLTIDE_OVERLAY=' "$envf"; then
      cp "$envf" "${envf}.bak"
      printf '\nSMALLTIDE_OVERLAY=%s\n' "$OVERLAY_TARGET" >> "$envf"
      echo "  patched $envf (backup: ${envf}.bak)"
    fi
  done
  if [[ "$PATCHED_ANY" -eq 0 && -f "$SMALLTIDE_DIR/.env" ]]; then
    envf="$SMALLTIDE_DIR/.env"
    PATCHED_ANY=1
    if ! grep -qE '^[[:space:]]*SMALLTIDE_OVERLAY=' "$envf"; then
      cp "$envf" "${envf}.bak"
      printf '\nSMALLTIDE_OVERLAY=%s\n' "$OVERLAY_TARGET" >> "$envf"
      echo "  patched $envf (backup: ${envf}.bak)"
    fi
  fi
  if [[ "$PATCHED_ANY" -eq 0 ]]; then
    echo "  No SmallTide .env.qwen4* or .env found. Add manually: SMALLTIDE_OVERLAY=$OVERLAY_TARGET"
  fi
fi

# Tsuki's own settings file (tsuki.env). The waking-log proxy reads it and starts the nightly dream;
# no cron job is registered.
set_env_line() {  # file key value: replace the first (possibly commented) KEY= line, else append
  local f="$1" k="$2" v="$3"
  if grep -qE "^[[:space:]]*#?[[:space:]]*${k}=" "$f"; then
    awk -v k="$k" -v v="$v" '!done && $0 ~ "^[[:space:]]*#?[[:space:]]*" k "=" { print k "=" v; done=1; next } { print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  else
    printf '%s=%s\n' "$k" "$v" >> "$f"
  fi
}
TSUKI_ENV="$SCRIPT_DIR/tsuki.env"
DREAM_AT="$DREAM_TIME"
[[ "$NO_SCHEDULE" -eq 1 ]] && DREAM_AT="off"
if [[ ! -f "$TSUKI_ENV" ]]; then
  echo "[3/3] Writing Tsuki settings: tsuki.env (nightly dream at ${DREAM_AT}, idle >= ${IDLE_MINS} min)..."
  cp "$SCRIPT_DIR/tsuki.env.example" "$TSUKI_ENV"
  set_env_line "$TSUKI_ENV" TSUKI_DREAM_AT "$DREAM_AT"
  set_env_line "$TSUKI_ENV" TSUKI_IDLE_MINS "$IDLE_MINS"
else
  # Keep the user's file; change only what was asked for on this command line.
  echo "[3/3] Keeping existing Tsuki settings: tsuki.env"
  if [[ "$DREAM_TIME_SET" -eq 1 || "$NO_SCHEDULE" -eq 1 ]]; then set_env_line "$TSUKI_ENV" TSUKI_DREAM_AT "$DREAM_AT"; fi
  if [[ "$IDLE_MINS_SET" -eq 1 ]]; then set_env_line "$TSUKI_ENV" TSUKI_IDLE_MINS "$IDLE_MINS"; fi
fi

chmod +x "$SCRIPT_DIR/tsuki-proxy.sh" "$SCRIPT_DIR/run-tonight.sh" 2>/dev/null || true

echo ""
echo "=== Tsuki ready on Linux! ==="
echo "  Settings        : $TSUKI_ENV"
echo "  Proxy           : ./tsuki-proxy.sh   (logs the day, starts the nightly dream at ${DREAM_AT})"
echo "  Dream (manual)  : ./run-tonight.sh"
echo "  Status          : $TSUKI_BIN status"
