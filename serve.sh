#!/usr/bin/env bash
# Staged FITQ2 Qwen4 TensorFold launcher.
# This script does not clone, build, download weights, or start a service during staging.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

abspath() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$ROOT" "$1" ;;
  esac
}

PACK_DIR="$(abspath "${PACK_DIR:-models/dakeldani/qwen4-35b-a3b-filibustero-legacy-FITQ2-5.7bpw}")"
DRAFTER_DIR="$(abspath "${DRAFTER_DIR:-models/dflash2-radixark-bf16}")"
BIN="$(abspath "${TENSORFOLD_BIN:-TensorFold/zig-out/native/bin/tensorfold-native}")"

MODE="${MODE:-balanced}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9000}"
NAME="${MODEL_NAME:-tofu}"
TEMPERATURE="${TEMPERATURE:-0}"
PARALLEL="${PARALLEL:-}"
CONTEXT="${CONTEXT:-}"
EMBED_RESIDENCY="${EMBED_RESIDENCY:-}"
RESIDENCY_DEFAULT=auto

case "$MODE" in
  balanced)
    PARALLEL="${PARALLEL:-4}"
    CONTEXT="${CONTEXT:-524288}"
    VOCAB=98592
    ;;
  single)
    PARALLEL="${PARALLEL:-1}"
    CONTEXT="${CONTEXT:-1048576}"
    VOCAB=98592
    ;;
  math)
    PARALLEL="${PARALLEL:-1}"
    CONTEXT="${CONTEXT:-1048576}"
    VOCAB=65536
    ;;
  batch)
    PARALLEL="${PARALLEL:-16}"
    CONTEXT="${CONTEXT:-8192}"
    VOCAB=98592
    ;;
  low-vram)
    PARALLEL="${PARALLEL:-4}"
    CONTEXT="${CONTEXT:-65536}"
    VOCAB=98592
    RESIDENCY_DEFAULT=host
    ;;
  *)
    printf "Unknown MODE='%s' (expected balanced|single|math|batch|low-vram)\n" "$MODE" >&2
    exit 2
    ;;
esac
EMBED_RESIDENCY="${EMBED_RESIDENCY:-$RESIDENCY_DEFAULT}"

if [[ ! -x "$BIN" ]]; then
  printf "TensorFold binary is not executable: %s\nSet TENSORFOLD_BIN after an external build.\n" "$BIN" >&2
  exit 1
fi
if [[ ! -d "$PACK_DIR" || ! -f "$PACK_DIR/fitq_manifest.json" || ! -f "$PACK_DIR/config.json" ]]; then
  printf "FITQ2 pack is missing fitq_manifest.json or config.json: %s\nSet PACK_DIR to a verified pack.\n" "$PACK_DIR" >&2
  exit 1
fi
if [[ ! -d "$DRAFTER_DIR" ]]; then
  printf "DFlash2 drafter directory is missing: %s\nSet DRAFTER_DIR; this template requires a drafter.\n" "$DRAFTER_DIR" >&2
  exit 1
fi
if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && -z "${TENSORFOLD_API_KEY:-}" ]]; then
  printf "Non-loopback HOST='%s' requires TENSORFOLD_API_KEY.\nUse HOST=127.0.0.1 for local keyless serving or export a key before binding.\n" "$HOST" >&2
  exit 1
fi

# These are Qwen4/FITQ2-specific knobs from the pinned reference engine.
export TF_QWEN4_PLE_POPULATE="${TF_QWEN4_PLE_POPULATE:-1}"
export TF_QWEN4_AGG_PREFILL="${TF_QWEN4_AGG_PREFILL:-1}"
export TF_QWEN4_DFLASH_CUBLAS="${TF_QWEN4_DFLASH_CUBLAS:-1}"
export TF_QWEN4_DFLASH_VOCAB="${TF_QWEN4_DFLASH_VOCAB:-$VOCAB}"
export TF_QWEN4_DFLASH_PRICES_MS="${TF_QWEN4_DFLASH_PRICES_MS:-20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69}"
unset TF_QWEN4_FUSED_ARGMAX
unset TF_QWEN4_DFLASH_SHARED_2
unset TF_QWEN4_LAZY_MAPS

ARGS=(
  serve "$PACK_DIR"
  --name "$NAME"
  --host "$HOST"
  --port "$PORT"
  --parallel "$PARALLEL"
  --context "$CONTEXT"
  --embedding-residency "$EMBED_RESIDENCY"
  --temperature "$TEMPERATURE"
  --drafter "$DRAFTER_DIR"
)

exec "$BIN" "${ARGS[@]}"
