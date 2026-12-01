#!/usr/bin/env bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /opt/.venv-h3-prob/bin/activate
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Scope the original-910 attention fallback to this experimental environment.
export PYTHONPATH=/opt/h3-prob/compat:${PYTHONPATH}
