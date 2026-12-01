#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd -- "$ROOT/.." && pwd)"
source "$PROJECT/env.sh"
export PYTHONPATH="$ROOT:$PROJECT/compat${PYTHONPATH:+:$PYTHONPATH}"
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
