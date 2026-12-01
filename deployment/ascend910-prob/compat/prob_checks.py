"""Validate finite values on AI Core and read flags once before returning a layer."""

import torch


class DeferredChecks:
    def __init__(self, context):
        self.context = context
        self.flags = []
        self.labels = []

    def require_finite(self, tensor, label, *, fp16_range=False):
        checked = tensor.float() if tensor.dtype == torch.bfloat16 else tensor
        magnitude = checked.abs()
        if fp16_range:
            self.flags.append((magnitude < 65504.0).all())
            self.labels.append('FP16 range/saturation boundary in ' + label)
        else:
            self.flags.append((magnitude <= torch.finfo(checked.dtype).max).all())
            self.labels.append('non-finite ' + label)

    def finish(self):
        if not self.flags:
            return
        passed = torch.stack(self.flags).cpu().tolist()
        for valid, label in zip(passed, self.labels):
            if not valid:
                raise FloatingPointError(self.context + ': ' + label)
