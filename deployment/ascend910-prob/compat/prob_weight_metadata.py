"""Scalar weight maxima only; versioned tensors, weak ownership, no FP16 cache."""

import math
import weakref

import torch


class WeightMetadata:
    def __init__(self):
        self.entries = {}
        self.hits = self.misses = self.bypasses = 0

    def maximum(self, weight, target):
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            self.bypasses += 1
            return None
        try:
            signature = (weight._version, weight.data_ptr(), tuple(weight.shape),
                         tuple(weight.stride()), weight.dtype, weight.device,
                         weight.storage_offset(), target)
        except RuntimeError:
            # Inference tensors cannot reliably detect updates; never cache.
            self.bypasses += 1
            return None
        key = id(weight)
        entry = self.entries.get(key)
        if entry is not None and entry[0]() is weight and entry[1] == signature:
            self.hits += 1
            return entry[2]
        self.misses += 1
        wide = weight.float()
        maximum = float(wide.abs().max().item()) if wide.numel() else 0.0
        if not math.isfinite(maximum):
            raise FloatingPointError('ProB weight metadata: non-finite weight')

        def expire(reference, key=key):
            if self.entries.get(key, (None,))[0] is reference:
                self.entries.pop(key, None)

        self.entries[key] = (weakref.ref(weight, expire), signature, maximum)
        return maximum
