#!/usr/bin/env bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
H3_PROB_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
H3_PROB_VENV_PATH="${H3_PROB_VENV_PATH:-$(dirname -- "$H3_PROB_PROJECT_ROOT")/.venv-h3-prob}"
source "$H3_PROB_VENV_PATH/bin/activate"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$H3_PROB_PROJECT_ROOT/compat${PYTHONPATH:+:$PYTHONPATH}"
