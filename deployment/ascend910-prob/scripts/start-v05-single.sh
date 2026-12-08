#!/usr/bin/env bash
set -eo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${H3_RUN_DIR:?Set H3_RUN_DIR to a new absolute output directory}"
case "$H3_RUN_DIR" in
  /*) ;;
  *) echo 'H3_RUN_DIR must be an absolute path' >&2; exit 2 ;;
esac
mkdir -p -- "$(dirname -- "$H3_RUN_DIR")"
mkdir -- "$H3_RUN_DIR"
source "$PROJECT/env.sh"
source "$PROJECT/scripts/enable-v05.sh"
export H3_PROB_T2VA_IDLE_CPU=1
export H3_PROB_STAGE_RELEASE_DIR="$H3_RUN_DIR/stage-release"
export H3_PROB_NATIVE_DIAGNOSTICS_DIR="$H3_RUN_DIR/native-attention"
export H3_PROB_ROWMAX_EVIDENCE_DIR="$H3_RUN_DIR/attention-kernels"
for setting in H3_PROB_DENOISE_TIMING_DIR H3_PROB_ATTN_FUSION_AB_DIR H3_PROB_NATIVE_VALIDATE \
  H3_PROB_ATTN_DIAGNOSTICS_DIR H3_PROB_QKV_DIAGNOSTICS_DIR \
  H3_PROB_MLP_UP_DIAGNOSTICS_DIR H3_PROB_MLP_DOWN_DIAGNOSTICS_DIR H3_PROB_ATTN_OUT_DIAGNOSTICS_DIR \
  H3_PROB_MLP_UP_REFERENCE_DIR H3_PROB_MLP_DOWN_REFERENCE_DIR H3_PROB_ATTN_OUT_REFERENCE_DIR; do
  unset "$setting"
done
exec bash "$PROJECT/optimizations-768p/start-stage-release.sh" "$@"
