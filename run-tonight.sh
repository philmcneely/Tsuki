#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
TSUKI_BIN="./target/release/tsuki"
if [[ ! -x "$TSUKI_BIN" && -x "./tsuki" ]]; then
  TSUKI_BIN="./tsuki"
fi
if [[ ! -x "$TSUKI_BIN" ]]; then
  echo "[tsuki] ERROR: tsuki binary not found at ./target/release/tsuki or ./tsuki. Run ./install.sh first." >&2
  exit 1
fi
exec "$TSUKI_BIN" sleep --opsd --auto-promote --consolidate-skills "$@"
