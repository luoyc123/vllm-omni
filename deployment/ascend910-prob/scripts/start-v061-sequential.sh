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
# Cumulative v0.6.1 defaults; older independent launchers are not needed.
export H3_PROB_NATIVE_ATTN=1
export H3_PROB_ATTN_DIRECT_STORE=1
export H3_PROB_LINEAR_CHUNK_ROWS=512
export H3_PROB_LINEAR_REUSE_FP32_INPUT=1
export H3_PROB_MODULATION_FP32_GATHER=1
export H3_PROB_BF16_FINITE_BITS=1
export H3_PROB_MODULATION_FUSION=all
export H3_PROB_NORM_INPUT_CORE=1
export H3_PROB_LINEAR_OUTPUT_CORE=1
export H3_PROB_MLP_LAYOUT_CORE=1
export H3_PROB_QK_LAYOUT_CORE=1
export H3_PROB_FINAL_NORM_CHUNK_ROWS=8192
export H3_PROB_LINEAR_INPUT_CORE=1
export H3_PROB_BATCH_FINITE_FLAGS=1
export H3_PROB_LINEAR_WEIGHT_METADATA=0
export H3_PROB_NATIVE_ROWMAX=query64_split
export H3_PROB_PRECOMPILED_NORM=1
export H3_PROB_PRECOMPILED_NORM_LAYOUT=1
export H3_PROB_COMPILER_MINIMAL_STARTUP=1
export H3_PROB_RUNTIME_MOVEMENT=1
export H3_PROB_RUNTIME_CAST=1
export H3_PROB_RUNTIME_ROPE=1
export H3_PROB_T2VA_IDLE_CPU=1
# Read once by the worker adapter; no per-request policy files.
export H3_PROB_STAGE_POLICY="${H3_PROB_STAGE_POLICY:-text}"
case "$H3_PROB_STAGE_POLICY" in
  text|full) ;;
  *) echo 'H3_PROB_STAGE_POLICY must be text or full' >&2; exit 2 ;;
esac
unset H3_PROB_STAGE_POLICY_FILE H3_PROB_RESTORE_RELEASED_WEIGHTS
export H3_PROB_PRECOMPILED_NORM_DIR="$H3_RUN_DIR/text-norm"
export H3_PROB_RUNTIME_MOVEMENT_DIR="$H3_RUN_DIR/runtime-movement"
export H3_PROB_RUNTIME_CAST_DIR="$H3_RUN_DIR/runtime-cast"
export H3_PROB_RUNTIME_ROPE_DIR="$H3_RUN_DIR/runtime-rope"
export H3_PROB_COMPILER_STARTUP_DIR="$H3_RUN_DIR/compiler-helper"
export H3_PROB_ROWMAX_CACHE="${H3_PROB_V06_CACHE:-$PROJECT/runtime/query64-attention}"
export H3_PROB_CANN_CACHE_DIR="${H3_PROB_CANN_CACHE_DIR:-$PROJECT/runtime/cann-cache}"
export ASCEND_CACHE_PATH="${ASCEND_CACHE_PATH:-$PROJECT/runtime/ascend-cache}"
export ASCEND_GLOBAL_LOG_LEVEL=3
mkdir -p -- "$H3_PROB_CANN_CACHE_DIR" "$ASCEND_CACHE_PATH"
export H3_PROB_STAGE_RELEASE_DIR="$H3_RUN_DIR/stage-release"
export H3_PROB_NATIVE_DIAGNOSTICS_DIR="$H3_RUN_DIR/native-attention"
export H3_PROB_ROWMAX_EVIDENCE_DIR="$H3_RUN_DIR/attention-kernels"
for setting in H3_PROB_DENOISE_TIMING_DIR H3_PROB_ATTN_FUSION_AB_DIR H3_PROB_NATIVE_VALIDATE \
  H3_PROB_ATTN_DIAGNOSTICS_DIR H3_PROB_QKV_DIAGNOSTICS_DIR \
  H3_PROB_MLP_UP_DIAGNOSTICS_DIR H3_PROB_MLP_DOWN_DIAGNOSTICS_DIR H3_PROB_ATTN_OUT_DIAGNOSTICS_DIR \
  H3_PROB_MLP_UP_REFERENCE_DIR H3_PROB_MLP_DOWN_REFERENCE_DIR H3_PROB_ATTN_OUT_REFERENCE_DIR; do
  unset "$setting"
done
export PYTHONPATH="$PROJECT/optimizations-768p/residency-site:$PROJECT/compat${PYTHONPATH:+:$PYTHONPATH}"
export H3_PROB_ATTN_FP16=1 H3_PROB_ATTN_FP16_CHECK=1
export H3_PROB_QKV_FP16=1 H3_PROB_QKV_FP16_CHECK=1
export H3_PROB_MLP_UP_FP16=1 H3_PROB_MLP_UP_FP16_CHECK=1
export H3_PROB_MLP_DOWN_FP16=1 H3_PROB_MLP_DOWN_FP16_CHECK=1
export H3_PROB_ATTN_OUT_FP16=1 H3_PROB_ATTN_OUT_FP16_CHECK=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=64
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=172800
exec vllm serve "${MODEL_DIR:-/models/MiniMax-H3/FL2VA}" \
  --omni --host 127.0.0.1 --port 18089 --trust-remote-code \
  --task-type fl2va --num-gpus 8 --tensor-parallel-size 8 --usp 1 --ring 1 \
  --text-encoder-tp-size 8 --dtype float16 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
  --enforce-eager --enable-diffusion-pipeline-profiler \
  --diffusion-attention-backend TORCH_SDPA "$@"
