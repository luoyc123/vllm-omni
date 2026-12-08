"""Validate finite values on AI Core and read flags once before returning a layer."""

import torch


class DeferredChecks:
    def __init__(self, context):
        self.context = context
        self.flags = []
        self.labels = []
        self.raw_flags = []

    def require_finite(self, tensor, label, *, fp16_range=False):
        if tensor.dtype == torch.bfloat16 and not fp16_range:
            from prob_bf16_checks import finite_flag

            from prob_layout_io import enabled

            batch = enabled('BATCH_FINITE_FLAGS')
            flag = finite_flag(tensor, raw=batch)
            if flag is not None:
                if batch:
                    self.raw_flags.append(len(self.flags))
                self.flags.append(flag)
                self.labels.append('non-finite ' + label)
                return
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
        flags = list(self.flags)
        groups = {}
        for index in self.raw_flags:
            groups.setdefault(flags[index].numel(), []).append(index)
        for indices in groups.values():
            grouped = torch.stack([flags[index].reshape(-1) for index in indices])
            reduced = (grouped == -1).all(dim=-1)
            for index, flag in zip(indices, reduced.unbind()):
                flags[index] = flag
        passed = torch.stack(flags).cpu().tolist()
        for valid, label in zip(passed, self.labels):
            if not valid:
                raise FloatingPointError(self.context + ': ' + label)
