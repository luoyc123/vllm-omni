#!/usr/bin/env bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/enable-v04.sh"
export H3_PROB_NATIVE_ROWMAX=postmax_vector_broadcast
export H3_PROB_LINEAR_INPUT_CORE=1
export H3_PROB_BATCH_FINITE_FLAGS=1
