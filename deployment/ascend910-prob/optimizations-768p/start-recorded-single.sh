#!/usr/bin/env bash
# Packaging helper: enable the recorded diagnostics and memory placement.
# One request per process; this does not implement DiT restoration.
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${H3_RUN_DIR:?Set H3_RUN_DIR to a new absolute output directory}"
case "$H3_RUN_DIR" in
  /*) ;;
  *) echo 'H3_RUN_DIR must be an absolute path' >&2; exit 2 ;;
esac
mkdir -p -- "$(dirname -- "$H3_RUN_DIR")"
mkdir -- "$H3_RUN_DIR"
export H3_PROB_T2VA_IDLE_CPU=1
export H3_PROB_MODULATION_FP32_GATHER=0
export H3_PROB_STAGE_RELEASE_DIR="$H3_RUN_DIR/stage-release"
export H3_PROB_T2VA_IDLE_DIAGNOSTICS_DIR="$H3_RUN_DIR/placement"
export H3_PROB_DENOISE_TIMING_DIR="$H3_RUN_DIR/denoise-timings"
for item in ATTN:attention QKV:qkv MLP_UP:mlp-up MLP_DOWN:mlp-down ATTN_OUT:attention-out; do
  prefix="${item%%:*}"
  folder="${item#*:}"
  export "H3_PROB_${prefix}_DIAGNOSTICS_DIR=$H3_RUN_DIR/$folder-diagnostics"
  case "$prefix" in
    MLP_UP|MLP_DOWN|ATTN_OUT)
      export "H3_PROB_${prefix}_REFERENCE_DIR=$H3_RUN_DIR/$folder-reference"
      ;;
  esac
done
exec bash "$ROOT/start-stage-release.sh" "$@"
