"""Checked direct FP32 PV to BF16 output assembly for SoC103."""
import os
import threading

import torch

from bf16_direct_store.queued_store import QueuedStore

_ENABLED = os.environ.get("H3_PROB_ATTN_DIRECT_STORE", "1") == "1"
_KERNELS = {}
_LOCK = threading.RLock()


def enabled(query, value, fp16_compute, output_dtype):
    return (_ENABLED and fp16_compute and output_dtype == torch.bfloat16
            and query.device.type == "npu" and torch.npu.get_soc_version() == 103
            and query.shape[-2] >= 128 and value.shape[-1] > 0 and value.shape[-1] % 16 == 0
            and not torch.is_grad_enabled()
            and not any(t.requires_grad for t in (query, value)))


def prepare(heads, total_rows, width):
    if not _ENABLED:
        return
    device = torch.npu.current_device()
    with _LOCK:
        for rows in {min(128, total_rows), total_rows % 128 or 128}:
            key = (device, heads, rows, total_rows, width)
            if key not in _KERNELS:
                _KERNELS[key] = QueuedStore(heads, rows, total_rows, width, 0)


def store(block, output, start):
    heads = block.numel() // (block.shape[-2] * block.shape[-1])
    rows, width = block.shape[-2:]
    key = (block.device.index, heads, rows, output.shape[-2], width)
    operator = _KERNELS.get(key)
    if operator is None:
        raise RuntimeError(f"Direct-store shape was not prepared: {key}")
    with _LOCK:
        operator.start = start
        operator.enqueue(block.reshape(heads, rows, width),
                         output.reshape(heads, output.shape[-2], width))


def close():
    with _LOCK:
        device = torch.npu.current_device()
        for key, operator in list(_KERNELS.items()):
            if key[0] == device:
                operator.close()
                del _KERNELS[key]
