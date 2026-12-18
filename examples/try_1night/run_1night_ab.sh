#!/usr/bin/env bash
set -euo pipefail

BASE_URL="http://127.0.0.1:8001"
MODEL="qwen4-35b-a3b"
MODEL_DIR="../smalltide/models/Qwen4-35B-A3B-NVFP4"
GROUP_SIZE=4
CONCURRENCY=4
MAX_TOKENS=3072
FULL=0
KEEP_OVERLAY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)     BASE_URL="$2"; shift 2 ;;
    --model)        MODEL="$2"; shift 2 ;;
    --model-dir)    MODEL_DIR="$2"; shift 2 ;;
    --group-size|-G) GROUP_SIZE="$2"; shift 2 ;;
    --concurrency)  CONCURRENCY="$2"; shift 2 ;;
    --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
    --full)         FULL=1; shift ;;
    --keep-overlay) KEEP_OVERLAY=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--base-url URL] [--model NAME] [--model-dir DIR] [-G 4] [--concurrency 4] [--full] [--keep-overlay]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TSUKI_BIN="$REPO_ROOT/target/release/tsuki"
if [[ ! -x "$TSUKI_BIN" && -x "$REPO_ROOT/tsuki" ]]; then
  TSUKI_BIN="$REPO_ROOT/tsuki"
fi
if [[ ! -x "$TSUKI_BIN" ]]; then
  echo "Error: $TSUKI_BIN not found. Run ./install.sh first." >&2
  exit 1
fi

MODEL_DIR_ABS="$(cd "$MODEL_DIR" && pwd)"
OUT_DIR="$REPO_ROOT/runs/try_1night"
mkdir -p "$OUT_DIR"

TRAIN_TASKS="$REPO_ROOT/tasks/scale100_train.jsonl"
EVAL_TASKS="$REPO_ROOT/tasks/scale100_test.jsonl"
LIMIT=16
MODE_DESC="QUICK demo (16 train / 16 test)"
if [[ "$FULL" -eq 1 ]]; then
  LIMIT=0
  MODE_DESC="FULL scale100 (95 train / 48 test)"
fi

BEFORE_EVAL="$OUT_DIR/before_eval.jsonl"
TRAIN_ROLLOUTS="$OUT_DIR/train_rollouts.jsonl"
OVERLAY_PATH="$OUT_DIR/overlay.safetensors"
AFTER_EVAL="$OUT_DIR/after_eval.jsonl"

echo "============================================================"
echo " Tsuki 1-Night A/B Starter Kit (Pure Rust, Zero Python)"
echo " BaseUrl : $BASE_URL  |  Model : $MODEL"
echo " Mode    : $MODE_DESC  |  G=$GROUP_SIZE"
echo "============================================================"

echo ""
echo "[1/6] Checking SmallTide server & resetting to Base weights..."
curl -fsS --max-time 10 "$BASE_URL/v1/models" >/dev/null || {
  echo "Error: Could not reach SmallTide at $BASE_URL. Start it first with: smalltide-cli serve <env file>" >&2
  exit 1
}
curl -fsS --max-time 60 -X POST "$BASE_URL/v1/overlay/reload" \
  -H "Content-Type: application/json" -d '{"overlay_path": null}' >/dev/null 2>&1 || \
  echo "  (Note: /v1/overlay/reload not available; assuming server started with base weights.)"

echo ""
echo "[2/6] Running Baseline (A) held-out eval -> $BEFORE_EVAL"
"$TSUKI_BIN" collect \
  --base-url "$BASE_URL" --model "$MODEL" \
  --tasks "$EVAL_TASKS" --out "$BEFORE_EVAL" \
  -G "$GROUP_SIZE" --concurrency "$CONCURRENCY" --max-tokens "$MAX_TOKENS" --seed 2026 --limit "$LIMIT"

echo ""
echo "[3/6] Collecting Night 1 training rollouts -> $TRAIN_ROLLOUTS"
"$TSUKI_BIN" collect \
  --base-url "$BASE_URL" --model "$MODEL" \
  --tasks "$TRAIN_TASKS" --out "$TRAIN_ROLLOUTS" \
  -G "$GROUP_SIZE" --concurrency "$CONCURRENCY" --max-tokens "$MAX_TOKENS" --seed 1000 --limit "$LIMIT"

echo ""
echo "[4/6] Running 1-Pass Method-B Woodbury Dream -> $OVERLAY_PATH"
# The dream loads the model in its own process. If the GPU cannot hold it next to the server at
# $BASE_URL, tsuki stops that SmallTide server for the dream and starts it again afterwards.
TSUKI_SERVER="$BASE_URL" "$TSUKI_BIN" dream \
  --model-dir "$MODEL_DIR_ABS" \
  --rollouts "$TRAIN_ROLLOUTS" \
  --out "$OVERLAY_PATH"

if [[ ! -f "$OVERLAY_PATH" ]]; then
  echo "Error: Dream did not produce $OVERLAY_PATH (check if rollouts had variance groups)." >&2
  exit 1
fi

echo ""
echo "[5/6] Hot-reloading Night 1 overlay & running After (B) held-out eval..."
curl -fsS --max-time 120 -X POST "$BASE_URL/v1/overlay/reload" \
  -H "Content-Type: application/json" \
  -d "{\"overlay_path\": \"$OVERLAY_PATH\"}"
echo ""

"$TSUKI_BIN" collect \
  --base-url "$BASE_URL" --model "$MODEL" \
  --tasks "$EVAL_TASKS" --out "$AFTER_EVAL" \
  -G "$GROUP_SIZE" --concurrency "$CONCURRENCY" --max-tokens "$MAX_TOKENS" --seed 2026 --limit "$LIMIT"

echo ""
echo "[6/6] Paired A/B Comparison (Base A -> After 1 Night B):"
"$TSUKI_BIN" compare --a "$BEFORE_EVAL" --b "$AFTER_EVAL"

if [[ "$KEEP_OVERLAY" -eq 0 ]]; then
  echo ""
  echo "Restoring Base weights on SmallTide (pass --keep-overlay to keep Night 1 loaded)..."
  curl -fsS --max-time 60 -X POST "$BASE_URL/v1/overlay/reload" \
    -H "Content-Type: application/json" -d '{"overlay_path": null}' >/dev/null 2>&1 || true
fi

echo ""
echo "Done! Artifacts saved in: $OUT_DIR"
